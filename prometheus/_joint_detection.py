"""Multi-exposure point-source detection on native detector grids."""
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.table import Table
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.signal import oaconvolve

from .ccddata import CCDData


_TILE = 256


def _footprint(info, grid):
    """Bound the projected detector perimeter in search-grid coordinates."""
    nx, ny = info['nx'], info['ny']
    x, y = np.linspace(0, nx - 1, 65), np.linspace(0, ny - 1, 65)
    sky = info['wcs'].pixel_to_world(
        np.r_[x, x, np.zeros_like(y), np.full_like(y, nx - 1)],
        np.r_[np.zeros_like(x), np.full_like(x, ny - 1), y, y])
    xy = np.column_stack(grid.world_to_pixel(sky))
    if not np.isfinite(xy).all():
        raise ValueError("Exposure lies outside the tangent plane. Split the survey into fields.")
    return np.floor(xy.min(axis=0)).astype(int)-1, np.ceil(xy.max(axis=0)).astype(int)+2


def _visit_image(info, seeds, match_radius):
    image = CCDData.read(info['file'])
    signal = np.asarray(image.data, dtype=float) - image.sky
    error = image.error
    good = np.isfinite(signal) & np.isfinite(error) & (error > 0)
    if image.mask is not None:
        good &= ~image.mask
    if seeds is not None:
        cat = info['table']
        sky = SkyCoord(cat['ra'], cat['dec'], unit='deg')
        source, detection, separation, _ = search_around_sky(seeds, sky, match_radius * u.arcsec)
        used_sources, used_detections = set(), set()
        for j in np.argsort(separation):
            a, b = source[j], detection[j]
            if a not in used_sources and b not in used_detections:
                used_sources.add(a)
                used_detections.add(b)
        indices = np.array(sorted(used_detections), dtype=int)
        if indices.size:
            x, y = info['wcs'].world_to_pixel(sky[indices])
            amp = np.asarray(cat['psfamp'][indices])
            keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(amp) & (amp > 0)
            stars = Table({'x': x[keep], 'y': y[keep], 'amp': amp[keep],
                           'sky': np.zeros(np.count_nonzero(keep))})
            info['psf'].sub(signal, stars, nocopy=True)
    weight = np.zeros_like(signal)
    weight[good] = 1.0 / np.square(error[good])
    signal[~good] = 0
    return signal, weight


def _matched_maps(info, signal, weight):
    """Compute signed numerator and Fisher information for a unit-flux PSF."""
    psf = info['psf']
    radius = int(np.ceil(psf.radius))
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
    xc, yc = info['nx'] // 2, info['ny'] // 2
    kernel = psf(dx + xc, dy + yc, [1., xc, yc]) / psf.flux_scale(xc, yc)
    kernel[np.hypot(dx, dy) > psf.radius] = 0
    kernel *= info['joint_flux_scale']
    numerator = oaconvolve(signal * weight, kernel[::-1, ::-1], mode='same')
    information = oaconvolve(weight, np.square(kernel[::-1, ::-1]), mode='same')
    minimum = 1e-8 * np.max(information)
    usable = information > minimum
    return np.where(usable, numerator, 0), np.where(usable, information, 0)


def _accumulate(info, bounds, grid, origin, planes, seeds, match_radius):
    signal, weight = _visit_image(info, seeds, match_radius)
    numerator, information = _matched_maps(info, signal, weight)
    (x0,y0), (x1,y1) = bounds
    for y in range(y0,y1,_TILE):
        for x in range(x0,x1,_TILE):
            xr, yr = min(x+_TILE,x1), min(y+_TILE,y1)
            gx, gy = np.meshgrid(np.arange(x,xr), np.arange(y,yr))
            px, py = info['wcs'].world_to_pixel(grid.pixel_to_world(gx, gy))
            valid = (px >= 0) & (px <= info['nx']-1) & (py >= 0) & (py <= info['ny']-1)
            coordinates = [py[valid],px[valid]]
            dst = np.s_[y-origin[1]:yr-origin[1],x-origin[0]:xr-origin[0]]
            sampled = map_coordinates(information, coordinates, order=1, prefilter=False)
            planes[0][dst][valid] += map_coordinates(numerator, coordinates, order=1, prefilter=False)
            planes[1][dst][valid] += sampled
            planes[2][dst][valid] += sampled > 0


def _score(numerator, information, coverage, min_visits):
    score = np.full(np.shape(information), -np.inf)
    good = (information > 0) & (coverage >= min_visits)
    score[good] = numerator[good] / np.sqrt(information[good])
    return score


def _find_peaks(planes, limit, min_visits):
    result = []
    ny, nx = planes[0].shape
    for y in range(0,ny,_TILE):
        for x in range(0,nx,_TILE):
            y1,x1 = min(y+_TILE,ny),min(x+_TILE,nx)
            ya,xa = max(0,y-1),max(0,x-1)
            region = np.s_[ya:min(y1+1,ny),xa:min(x1+1,nx)]
            score = _score(*(plane[region] for plane in planes), min_visits)
            peak = (score >= limit) & (score == maximum_filter(score, size=3))
            rows, cols = np.nonzero(peak[y-ya:y1-ya,x-xa:x1-xa])
            result.extend(zip(cols+x, rows+y))
    return np.asarray(result, dtype=float).reshape(-1,2)


def _native_score(images, coordinates, seeds, match_radius):
    """Evaluate the PSF at fractional pixel centers using the original data."""
    numerator, information = np.zeros((2, len(coordinates)))
    coverage = np.zeros(len(coordinates), dtype=int)
    for info in images:
        px, py = info['wcs'].world_to_pixel(coordinates)
        inside = np.flatnonzero((px >= 0) & (px < info['nx']) & (py >= 0) & (py < info['ny']))
        if not inside.size:
            continue
        signal, weight = _visit_image(info, seeds, match_radius)
        psf = info['psf']
        radius = psf.radius
        for j in inside:
            x, y = px[j], py[j]
            xa, xb = max(0, int(np.ceil(x-radius))), min(info['nx'], int(np.floor(x+radius))+1)
            ya, yb = max(0, int(np.ceil(y-radius))), min(info['ny'], int(np.floor(y+radius))+1)
            gy,gx = np.mgrid[ya:yb,xa:xb]
            profile = psf(gx,gy,[1.,x,y]) * (info['joint_flux_scale'] / psf.flux_scale(x,y))
            profile[np.hypot(gx-x,gy-y) > radius] = 0
            w = weight[ya:yb,xa:xb] * profile
            ivar = np.sum(w * profile)
            if ivar > 0:
                coverage[j] += 1
                numerator[j] += np.sum(w * signal[ya:yb,xa:xb])
                information[j] += ivar
    return numerator, information, coverage


def _band_candidates(images, grid, threshold, min_visits, seeds,
                     match_radius, scratch_dir, max_grid_points):
    bounds = [_footprint(info, grid) for info in images]
    origin = np.min([pair[0] for pair in bounds],axis=0)
    end = np.max([pair[1] for pair in bounds],axis=0)
    nx,ny = map(int,end-origin)
    if nx*ny > max_grid_points:
        raise ValueError('Joint detection grid is too large. Split the exposures into overlapping fields.')
    # One set of planes per filter. Only the active exposure and sky tiles are
    # used for accumulation. Explicitly close the mappings before deleting files.
    with TemporaryDirectory(prefix='prometheus-detection-', dir=scratch_dir) as directory:
        planes = []
        try:
            for name, dtype in (('numerator','float64'), ('information','float64'), ('coverage','uint32')):
                planes.append(np.memmap(Path(directory)/name, mode='w+', dtype=dtype, shape=(ny,nx)))
            for info,bound in zip(images,bounds):
                _accumulate(info, bound, grid, origin, planes, seeds, match_radius)
            points = _find_peaks(planes, max(1.,threshold-1.), min_visits) + origin
        finally:
            for plane in planes:
                plane._mmap.close()
    if not len(points):
        return []
    if seeds is not None:
        coordinates = grid.pixel_to_world(*points.T)
        points = points[coordinates.match_to_catalog_sky(seeds)[1].arcsec > match_radius]
    if not len(points):
        return []
    # Refine on native pixels with two successively finer sub-grid searches.
    stencil = np.array([(x,y) for y in (0,-1,1) for x in (0,-1,1)])
    for step in (0.5,0.25):
        trial = points[:,None,:] + step * stencil
        sky = grid.pixel_to_world(*trial.reshape(-1,2).T)
        numerator, information, coverage = _native_score(images,sky,seeds,match_radius)
        scores = _score(numerator,information,coverage,min_visits).reshape(-1,len(stencil))
        best = np.argmax(scores,axis=1)
        row = np.arange(len(points))
        points = trial[row,best]
    significance = scores[row, best].copy()
    visit_count = coverage.reshape(scores.shape)[row, best].copy()
    # Fit local parabolas through the central samples on each axis. Check
    # proposed sub-grid positions with the detector PSFs before accepting them.
    central = np.flatnonzero((best == 0) & np.isfinite(scores[:, [0, 1, 2, 3, 6]]).all(axis=1))
    if len(central):
        peak = scores[central, 0, None]
        left = scores[central][:, [1, 3]]
        right = scores[central][:, [2, 6]]
        curvature = 2 * peak - left - right
        delta = np.divide(0.125 * (right - left), curvature, out=np.zeros_like(curvature),
                          where=np.isfinite(curvature) & (curvature > 0))
        delta = np.clip(delta, -.125, .125)
        trial = points[central] + delta
        sky = grid.pixel_to_world(*trial.T)
        numerator, information, counts = _native_score(images, sky, seeds, match_radius)
        refined = _score(numerator, information, counts, min_visits)
        improved = refined > significance[central]
        chosen = central[improved]
        points[chosen] = trial[improved]
        significance[chosen] = refined[improved]
        visit_count[chosen] = counts[improved]
    return list(zip(grid.pixel_to_world(*points.T), significance, visit_count))


def build_master(images, seed_builder, *, threshold=5., samples_per_fwhm=3.,
                 spacing_arcsec=None, match_radius_arcsec=None, min_visits=2,
                 flux_scales=None, use_catalog_seeds=True, scratch_dir=None,
                 max_grid_points=50_000_000):
    """Build a list of unique sources using catalog seeds and joint detections."""
    if not images:
        raise ValueError('No exposures available for joint detection')
    if not 0 < threshold < np.inf or not 0 < samples_per_fwhm < np.inf:
        raise ValueError('Detection threshold and samples_per_fwhm must be positive and finite')
    if min_visits < 1 or int(min_visits) != min_visits or max_grid_points < 1:
        raise ValueError('min_visits must be a positive integer and max_grid_points must be positive')
    scales = np.ones(len(images)) if flux_scales is None else np.asarray(flux_scales, dtype=float)
    if scales.shape != (len(images),) or not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError('flux_scales must contain one positive finite factor per exposure')
    images = [dict(info, joint_flux_scale=scale) for info,scale in zip(images,scales)]
    widths = [info['psf'].fwhm() * np.min(proj_plane_pixel_scales(info['wcs'].celestial)) * 3600
              for info in images]
    narrowest = min(widths)
    spacing = narrowest / samples_per_fwhm if spacing_arcsec is None else spacing_arcsec
    match_radius = narrowest / 2 if match_radius_arcsec is None else match_radius_arcsec
    if not 0 < spacing < np.inf or not 0 < match_radius < np.inf:
        raise ValueError('Joint grid spacing and matching radius must be positive and finite')
    sky_centers = SkyCoord([info['cenra'] for info in images],
                           [info['cendec'] for info in images],unit='deg')
    vector = sky_centers.cartesian.xyz.mean(axis=1)
    center = SkyCoord(x=vector[0],y=vector[1],z=vector[2],representation_type='cartesian')
    grid = WCS(naxis=2)
    grid.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    grid.wcs.crval = [center.spherical.lon.deg, center.spherical.lat.deg]
    grid.wcs.crpix = [1., 1.]
    grid.wcs.cdelt = [spacing / 3600] * 2
    master = seed_builder(images if use_catalog_seeds else [], dcr=match_radius, mindet=min_visits)
    seeds = SkyCoord(master['ra'],master['dec'],unit='deg') if len(master) else None
    master['joint_snr'] = np.full(len(master),np.nan)
    bands = sorted({info['filter'] for info in images})
    master['detection_filter'] = np.full(len(master),'',dtype=f'U{max(map(len,bands))}')
    candidates = []
    for band in bands:
        exposures = [info for info in images if info['filter']==band]
        if len(exposures) >= min_visits:
            candidates.extend((sky,snr,count,band) for sky,snr,count in _band_candidates(
                exposures,grid,threshold,min_visits,seeds,match_radius,
                scratch_dir,max_grid_points) if snr >= threshold)
    if candidates:
        candidates.sort(key=lambda row: -row[1])
        sky = SkyCoord([row[0] for row in candidates])
        left,right,_,_ = search_around_sky(sky,sky,match_radius*u.arcsec)
        neighbors = {}
        for a,b in zip(left,right):
            if b>a:
                neighbors.setdefault(a,[]).append(b)
        duplicate = np.zeros(len(candidates),dtype=bool)
        if seeds is not None:
            duplicate |= sky.match_to_catalog_sky(seeds)[1].arcsec <= match_radius
        for i,(position,snr,count,band) in enumerate(candidates):
            if not duplicate[i]:
                duplicate[neighbors.get(i,[])] = True
                master.add_row(dict(ra=position.ra.deg,dec=position.dec.deg,amp=0.,flux=0.,
                                    nmeas=count,objid=len(master)+1,joint_snr=snr,
                                    detection_filter=band))
    master.meta['joint_spacing_arcsec'] = float(spacing)
    master.meta['joint_threshold'] = float(threshold)
    return master
