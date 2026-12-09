"""Resample and combine science exposures on a common celestial grid."""
from copy import deepcopy
from operator import index
from os import fspath

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter

from ._joint_detection import _TILE, _footprint, _sampled_projection
from .ccddata import CCDData
from .sky import nativesky

try:
    from ._models_cpp import resample_lanczos3 as _native_lanczos3
except ImportError:
    _native_lanczos3 = None
try:
    from ._models_cpp import estimate_background
except ImportError:
    estimate_background = None


def _science_hdu(hdus):
    if 'SCI' in hdus:
        return hdus['SCI']
    return hdus[0] if hdus[0].header.get('NAXIS', 0) else hdus[1]


def _read_exposure(source):
    if isinstance(source, CCDData):
        return source
    with fits.open(fspath(source), memmap=False) as hdus:
        if any(name in hdus for name in ('SCI', 'ERR', 'MASK', 'SKY', 'DQ')):
            science = _science_hdu(hdus)
            data = np.asarray(science.data, dtype=float)
            error, mask, sky, dq = (hdus[name].data if name in hdus else None
                                    for name in ('ERR', 'MASK', 'SKY', 'DQ'))
            if mask is not None:
                mask = np.asarray(mask, dtype=bool)
            if dq is not None:
                bad = (dq & 1) != 0
                mask = bad if mask is None else mask | bad
            unit = science.header.get('BUNIT', 'adu')
            return CCDData(data, error=error, mask=mask, sky=sky, wcs=WCS(science.header),
                           unit='adu' if unit.upper() == 'ADU' else unit, meta=science.header)
    return CCDData.read(fspath(source))


def _geometry(exposure):
    if isinstance(exposure, CCDData):
        wcs, shape = exposure.wcs, exposure.shape
    else:
        with fits.open(fspath(exposure), memmap=True) as hdus:
            hdu = _science_hdu(hdus)
            wcs, shape = WCS(hdu.header), hdu.shape
    if (wcs is None or not wcs.is_celestial or wcs.pixel_n_dim != 2
            or len(shape) != 2 or min(shape) < 1):
        raise ValueError('Each exposure must have a two-dimensional celestial WCS')
    return wcs, shape


def _tan_grid(geometries, center, pixel_scale, rotation, shape):
    if center is None:
        coordinates = SkyCoord([wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2).icrs
                                for wcs, (ny, nx) in geometries])
        direction = coordinates.cartesian.xyz.mean(axis=1)
        if np.linalg.norm(direction) < 1.e-8:
            raise ValueError('Unable to determine a common tangent point')
        center = SkyCoord(x=direction[0], y=direction[1], z=direction[2],
                          representation_type='cartesian', frame='icrs')
    elif not isinstance(center, SkyCoord):
        center = SkyCoord(*center, unit='deg', frame='icrs')
    center = center.icrs
    if pixel_scale is None:
        pixel_scale = min(np.min(proj_plane_pixel_scales(wcs)) * 3600
                          for wcs, _ in geometries)
    scale = u.Quantity(pixel_scale, u.arcsec).to_value(u.deg)
    angle = u.Quantity(rotation, u.deg).to_value(u.rad)
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(angle):
        raise ValueError('Pixel scale must be positive and rotation must be finite')
    grid = WCS(naxis=2)
    grid.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    grid.wcs.crval = [center.spherical.lon.deg, center.spherical.lat.deg]
    grid.wcs.cdelt = [-scale, scale]
    grid.wcs.pc = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    grid.wcs.crpix = [1., 1.] if shape is None else [(shape[1] + 1) / 2,
                                                     (shape[0] + 1) / 2]
    return grid


def _bilinear(data, variance, valid, x, y):
    """Return the value and diagonal variance of a mask-aware bilinear sample."""
    ny, nx = data.shape
    # Account for WCS roundoff at an exact detector edge.
    eps = 1.e-7
    inside = ((x >= -eps) & (x <= nx - 1 + eps) &
              (y >= -eps) & (y <= ny - 1 + eps))
    if not inside.any():
        return inside, np.empty(0), np.empty(0)
    x = np.clip(x[inside], 0, nx - 1)
    y = np.clip(y[inside], 0, ny - 1)
    ix, iy = x.astype(int), y.astype(int)
    dx, dy = x - ix, y - iy
    value = np.zeros(len(x))
    noise = np.zeros_like(value)
    support = np.zeros_like(value)
    for ox, fx in ((0, 1 - dx), (1, dx)):
        for oy, fy in ((0, 1 - dy), (1, dy)):
            cols, rows = np.minimum(ix + ox, nx - 1), np.minimum(iy + oy, ny - 1)
            good = valid[rows, cols]
            fraction = (fx * fy)[good]
            value[good] += fraction * data[rows[good], cols[good]]
            noise[good] += fraction**2 * variance[rows[good], cols[good]]
            support[good] += fraction
    # Require at least half of the interpolation stencil's weight.
    enough = support >= .5
    inside[inside] = enough
    return inside, value[enough] / support[enough], noise[enough] / support[enough]**2


def _lanczos3(data, variance, valid, x, y):
    """Resample with a separable, six-tap Lanczos kernel on each axis."""
    ny, nx = data.shape
    eps = 1.e-7
    inside = ((x >= -eps) & (x <= nx - 1 + eps) &
              (y >= -eps) & (y <= ny - 1 + eps))
    x = np.clip(x[inside], 0, nx - 1)
    y = np.clip(y[inside], 0, ny - 1)
    # Make mathematically integer positions exact after WCS roundoff.
    x = np.where(np.abs(x - np.rint(x)) < eps, np.rint(x), x)
    y = np.where(np.abs(y - np.rint(y)) < eps, np.rint(y), y)
    ix, iy = x.astype(int), y.astype(int)
    offsets = np.arange(-2, 4)
    ux = (x - ix)[None, :] - offsets[:, None]
    uy = (y - iy)[None, :] - offsets[:, None]
    wx = np.sinc(ux) * np.sinc(ux / 3)
    wy = np.sinc(uy) * np.sinc(uy / 3)
    wx[(np.abs(ux) >= 3) | ((ux == np.rint(ux)) & (ux != 0))] = 0.
    wy[(np.abs(uy) >= 3) | ((uy == np.rint(uy)) & (uy != 0))] = 0.
    value = np.zeros(len(x))
    noise = np.zeros_like(value)
    signed_support = np.zeros_like(value)
    abs_support = np.zeros_like(value)
    full_support = np.sum(np.abs(wx), axis=0) * np.sum(np.abs(wy), axis=0)
    for oy, fy in zip(offsets, wy):
        rows = iy + oy
        in_rows = (rows >= 0) & (rows < ny)
        rows = np.clip(rows, 0, ny - 1)
        for ox, fx in zip(offsets, wx):
            cols = ix + ox
            in_cols = (cols >= 0) & (cols < nx)
            cols = np.clip(cols, 0, nx - 1)
            good = in_rows & in_cols & valid[rows, cols]
            fraction = (fx * fy)[good]
            value[good] += fraction * data[rows[good], cols[good]]
            noise[good] += fraction**2 * variance[rows[good], cols[good]]
            signed_support[good] += fraction
            abs_support[good] += np.abs(fraction)
    # Reject mostly masked stencils and nearly cancelling signed kernels.
    enough = (abs_support >= .5 * full_support) & (signed_support >= .25 * abs_support)
    inside[inside] = enough
    norm = signed_support[enough]
    return inside, value[enough] / norm, noise[enough] / norm**2


def _visit_tiles(image, data, variance, grid, bounds, projection, resample):
    """Yield (destination, usable, values, noise) for each output tile of a visit."""
    valid = np.isfinite(data) & np.isfinite(variance) & (variance > 0)
    if image.mask is not None:
        valid &= ~np.asarray(image.mask, dtype=bool)
    if resample is _native_lanczos3:
        valid = np.ascontiguousarray(valid)
    transform = _sampled_projection(image.wcs, grid, bounds) if projection == 'spline' else None
    (x0, y0), (x1, y1) = bounds
    for y in range(y0, y1, _TILE):
        ys = np.arange(y, min(y + _TILE, y1))
        for x in range(x0, x1, _TILE):
            xs = np.arange(x, min(x + _TILE, x1))
            if transform is None:
                gx, gy = np.meshgrid(xs, ys)
                px, py = image.wcs.world_to_pixel(grid.pixel_to_world(gx, gy))
            else:
                px, py = (spline(xs, ys).T for spline in transform)
            usable, values, noise = resample(data, variance, valid, px, py)
            yield np.s_[y:y + len(ys), x:x + len(xs)], usable, values, noise


def _mesh_size(box_size):
    box = np.broadcast_to(np.asarray(box_size), (2,))
    if not np.all(np.isfinite(box)) or np.any(box < 1) or np.any(box != np.round(box)):
        raise ValueError('sky_box_size must be one or two positive integers (x, y)')
    return int(box[0]), int(box[1])


def _visit_sky(image, subtract_sky, sky_box_size):
    """Return the sky to remove from one visit, or None."""
    if callable(subtract_sky):
        sky = subtract_sky(image)
    elif not subtract_sky:
        return None
    elif sky_box_size is None:
        sky = image.sky
    else:
        sky = nativesky(image, box_size=_mesh_size(sky_box_size))
    sky = np.asarray(sky, dtype=float)
    if sky.shape != image.shape:
        raise ValueError('The sky estimate must match the exposure shape')
    return sky


def _prepare_visit(source, scale, unit, subtract_sky, sky_box_size, resample):
    image = _read_exposure(source)
    unit = image.unit if unit is None else unit
    conversion = image.unit.to(unit) * scale
    sky = _visit_sky(image, subtract_sky, sky_box_size)
    data = (image.data if sky is None else image.data - sky) * conversion
    variance = np.square(image.error * conversion)
    if resample is _native_lanczos3:
        # Convert each visit once for the contiguous native kernel.
        data = np.ascontiguousarray(data, dtype=float)
        variance = np.ascontiguousarray(variance, dtype=float)
    return image, data, variance, unit


def _local_background(image, valid):
    """Large-scale level of the outlier reference, used to scale its tolerance."""
    if estimate_background is not None:
        try:
            return np.asarray(estimate_background(np.where(valid, image, 0.).astype(np.float32),
                                                  ~valid, 64, 64), dtype=float)
        except (ValueError, RuntimeError):
            pass
    return np.full(image.shape, np.median(image[valid]) if valid.any() else 0.)


def _outlier_reference(planes, extremes, coverage, fraction):
    """Build the trimmed reference image, its variance, and the outlier tolerance.

    The brightest contribution is dropped wherever at least two visits overlap,
    and the faintest as well where at least four do, so a single cosmic ray or
    satellite trail never enters the reference it is compared with.
    """
    signal, weight, variance = (plane.copy() for plane in planes[:3])
    (high, high_coef, high_noise), (low, low_coef, low_noise) = extremes
    for drop, value, coef, noise in ((coverage >= 2, high, high_coef, high_noise),
                                     (coverage >= 4, low, low_coef, low_noise)):
        signal[drop] -= coef[drop] * value[drop]
        weight[drop] -= coef[drop]
        variance[drop] -= coef[drop]**2 * noise[drop]
    has_ref = (coverage >= 2) & (weight > 0)
    reference = np.zeros(coverage.shape)
    reference_var = np.zeros(coverage.shape)
    np.divide(signal, weight, out=reference, where=has_ref)
    np.divide(np.maximum(variance, 0.), np.square(weight), out=reference_var, where=has_ref)
    tolerance = np.zeros(coverage.shape)
    if fraction > 0 and has_ref.any():
        level = reference - _local_background(reference, has_ref)
        peak = maximum_filter(np.where(has_ref, level, -np.inf), size=3)
        tolerance = fraction * np.clip(np.where(has_ref, peak, 0.), 0., None)
    return has_ref, reference, reference_var, tolerance


def coadd(exposures, *, method='ivar', projection='spline', resampling='bilinear',
          output_wcs=None,
          shape=None, center=None, pixel_scale=None, rotation=0., weights=None,
          flux_scales=None, subtract_sky=False, sky_box_size=None,
          reject_outliers=False, outlier_nsigma=5., outlier_fraction=2.,
          outlier_grow=2, outlier_sides='positive', return_coverage=False,
          return_rejected=False, max_pixels=50_000_000):
    """Stack Prometheus CCDData images or FITS paths using a celestial WCS.

    Methods are inverse-variance weighted mean ('ivar'), mean ('mean'), and
    sum ('sum'). Optional per-exposure weights multiply the method's weights.
    Flux scales multiply both input data and their errors. Projection is
    'exact' or 'spline', with exact WCS used if the spline fails validation.
    Resampling is 'bilinear' or 'lanczos' (Lanczos-3).

    Supply an output WCS and (rows, columns) shape, or let the function build
    a TAN grid. Its center is a SkyCoord or (RA, Dec) in degrees, pixel scale
    is in arcseconds, and rotation is in degrees. By default the grid covers
    all exposure footprints. An explicit shape centers the TAN grid on the
    requested tangent point.

    Set subtract_sky=True to remove each visit's sky before stacking: the
    exposure's own sky (a SKY extension, a supplied array, or its sky
    function) or, if sky_box_size is given, the native mesh estimate with
    that mesh size in pixels (one integer, or (x, y)). Large meshes keep
    extended light. subtract_sky may also be a function of the exposure that
    returns its sky.

    Set reject_outliers=True for a second pass that removes cosmic rays,
    satellite trails and other single-visit artefacts. The first pass builds
    a reference stack without each pixel's brightest contribution (and its
    faintest one where four or more visits overlap). The second pass drops a
    resampled visit pixel that exceeds the reference by more than
    outlier_nsigma times the combined error plus outlier_fraction times the
    local peak of the background-subtracted reference, then grows the
    rejected area by outlier_grow pixels. The fractional term keeps the cores
    of stars from sharper visits; the grow covers Lanczos ringing. Where
    every contribution to a pixel is rejected, the least deviant one is
    kept, so rejection never opens holes. Use outlier_sides='both' to also
    reject pixels below the reference. Pixels covered by one visit are not
    tested.
    Rejection resamples every visit twice.

    Returns a CCDData with propagated errors and a mask for zero coverage.
    Set return_coverage=True to also receive the count of contributing
    exposures, and return_rejected=True for the count of rejected visit
    pixels, in that order after the stack.
    Resampling preserves surface brightness and propagates diagonal variances.
    """
    exposures = list(exposures)
    if not exposures:
        raise ValueError('At least one exposure is required')
    if method not in ('ivar', 'mean', 'sum') or projection not in ('exact', 'spline'):
        raise ValueError("Use method='ivar', 'mean', or 'sum' and projection='exact' or 'spline'")
    resamplers = {'bilinear': _bilinear, 'lanczos': _native_lanczos3 or _lanczos3}
    if resampling not in resamplers:
        raise ValueError("Use resampling='bilinear' or 'lanczos'")
    resample = resamplers[resampling]
    if outlier_sides not in ('positive', 'both'):
        raise ValueError("Use outlier_sides='positive' or 'both'")
    if reject_outliers and not (np.isfinite(outlier_nsigma) and outlier_nsigma > 0
                                and np.isfinite(outlier_fraction) and outlier_fraction >= 0
                                and index(outlier_grow) >= 0):
        raise ValueError('Outlier nsigma must be positive, fraction and grow nonnegative')
    if sky_box_size is not None:
        _mesh_size(sky_box_size)
    n = len(exposures)
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    scales = np.ones(n) if flux_scales is None else np.asarray(flux_scales, dtype=float)
    if (weights.shape != (n,) or not np.all(np.isfinite(weights) & (weights >= 0))
            or not np.any(weights > 0)):
        raise ValueError('Supply one finite nonnegative weight per exposure and a positive weight')
    if scales.shape != (n,) or not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError('Supply one finite positive flux scale per exposure')
    if output_wcs is not None:
        if center is not None or pixel_scale is not None or rotation != 0:
            raise ValueError('TAN geometry options cannot be combined with output_wcs')
        if not output_wcs.is_celestial or output_wcs.pixel_n_dim != 2:
            raise ValueError('output_wcs must be a two-dimensional celestial WCS')
        shape = output_wcs.array_shape if shape is None else shape
        if shape is None:
            raise ValueError('Supply shape for an output WCS without an array shape')
    if shape is not None:
        shape = tuple(index(axis) for axis in shape)
        if len(shape) != 2 or min(shape) <= 0:
            raise ValueError('shape must be two positive dimensions in (rows, columns) order')
    active = [(exposure, weight, scale) for exposure, weight, scale
              in zip(exposures, weights, scales) if weight > 0]
    geometries = [_geometry(source) for source, _, _ in active]
    grid = (_tan_grid(geometries, center, pixel_scale, rotation, shape)
            if output_wcs is None else deepcopy(output_wcs))
    bounds = [_footprint(dict(wcs=wcs, nx=nx, ny=ny), grid)
              for wcs, (ny, nx) in geometries]
    if shape is None:
        lower = np.min([lo for lo, _ in bounds], axis=0)
        upper = np.max([hi for _, hi in bounds], axis=0)
        grid.wcs.crpix -= lower
        shape = tuple((upper - lower)[::-1])
        bounds = [(lo - lower, hi - lower) for lo, hi in bounds]
    if shape[0] * shape[1] > max_pixels:
        raise ValueError('Output grid exceeds max_pixels')
    grid.array_shape = shape
    planes = [np.zeros(shape) for _ in range(3)]
    coverage = np.zeros(shape, dtype=np.uint32)
    planes.append(coverage)
    rejected = np.zeros(shape, dtype=np.uint32)
    visits = []
    for (source, weight, scale), (lo, hi) in zip(active, bounds):
        tile = np.maximum(lo, 0), np.minimum(hi, shape[::-1])
        if not np.any(tile[0] >= tile[1]):
            visits.append((source, weight, scale, tile))
    extremes = None
    if reject_outliers:
        extremes = [[np.full(shape, -np.inf, dtype=np.float32), np.zeros(shape, np.float32),
                     np.zeros(shape, np.float32)],
                    [np.full(shape, np.inf, dtype=np.float32), np.zeros(shape, np.float32),
                     np.zeros(shape, np.float32)]]
    unit = None

    def contributions():
        nonlocal unit
        for source, weight, scale, tile in visits:
            image, data, variance, unit = _prepare_visit(source, scale, unit, subtract_sky,
                                                         sky_box_size, resample)
            for dst, usable, values, noise in _visit_tiles(image, data, variance, grid, tile,
                                                           projection, resample):
                coefficient = weight / noise if method == 'ivar' else np.full(len(values), weight)
                yield dst, usable, values, noise, coefficient

    def accumulate(dst, where, values, noise, coefficient):
        planes[0][dst][where] += coefficient * values
        planes[1][dst][where] += coefficient
        planes[2][dst][where] += coefficient**2 * noise
        planes[3][dst][where] += 1

    for dst, usable, values, noise, coefficient in contributions():
        accumulate(dst, usable, values, noise, coefficient)
        if extremes is not None:
            rows, cols = np.nonzero(usable)
            for (extreme, coef, var), better in zip(extremes, (np.greater, np.less)):
                view = extreme[dst]
                take = better(values, view[rows, cols])
                r, c = rows[take], cols[take]
                view[r, c] = values[take]
                coef[dst][r, c] = coefficient[take]
                var[dst][r, c] = noise[take]

    if reject_outliers:
        has_ref, reference, reference_var, tolerance = _outlier_reference(
            planes, extremes, coverage, outlier_fraction)
        del extremes
        for plane in planes:
            plane[...] = 0
        grow = np.ones((3, 3), dtype=bool)
        # The least deviant rejected contribution per pixel, restored where every
        # contribution was rejected (e.g. two visits, one ringing around a cosmic ray).
        best = [np.full(shape, np.inf, dtype=np.float32)] + [np.zeros(shape) for _ in range(3)]
        for dst, usable, values, noise, coefficient in contributions():
            difference = values - reference[dst][usable]
            if outlier_sides == 'both':
                difference = np.abs(difference)
            sigma = np.sqrt(noise + reference_var[dst][usable])
            excess = difference - outlier_nsigma * sigma - tolerance[dst][usable]
            direct = np.zeros(usable.shape, dtype=bool)
            direct[usable] = has_ref[dst][usable] & (excess > 0)
            if not direct.any():
                accumulate(dst, usable, values, noise, coefficient)
                continue
            flagged = direct
            if outlier_grow > 0:
                flagged = binary_dilation(direct, structure=grow,
                                          iterations=outlier_grow) & usable
            keep = ~flagged[usable]
            accumulate(dst, usable & ~flagged, values[keep], noise[keep], coefficient[keep])
            rejected[dst][flagged] += 1
            # Rank rejected pixels by how deviant they are. Grown pixels inherit the
            # deviation of the outlier they surround.
            severity = np.zeros(usable.shape)
            severity[usable] = np.where(direct[usable], excess / sigma, 0.)
            if outlier_grow > 0:
                severity = np.where(direct, severity,
                                    maximum_filter(severity, size=2 * outlier_grow + 1))
            rows, cols = np.nonzero(flagged)
            score = severity[rows, cols]
            view = best[0][dst]
            take = score < view[rows, cols]
            r, c = rows[take], cols[take]
            values, noise, coefficient = (a[~keep][take] for a in (values, noise, coefficient))
            view[r, c] = score[take]
            best[1][dst][r, c] = coefficient * values
            best[2][dst][r, c] = coefficient
            best[3][dst][r, c] = coefficient**2 * noise
        hole = (coverage == 0) & (rejected > 0)
        for plane, value in zip(planes[:3], best[1:]):
            plane[hole] += value[hole]
        coverage[hole] = 1
        rejected[hole] -= 1
    signal, total_weight, variance = planes[:3]
    covered = coverage > 0
    if method != 'sum':
        np.divide(signal, total_weight, out=signal, where=covered)
        np.divide(variance, np.square(total_weight), out=variance, where=covered)
    error = np.sqrt(variance)
    error[~covered] = 1.e30
    stacked = CCDData(signal, error=error, mask=~covered, wcs=grid, unit=unit,
                      meta=grid.to_header(relax=True))
    extras = ([coverage] if return_coverage else []) + ([rejected] if return_rejected else [])
    return (stacked, *extras) if extras else stacked
