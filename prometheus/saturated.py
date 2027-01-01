#!/usr/bin/env python

"""SATURATED.PY - Find and fit stars whose cores are masked.

Bright stars can saturate so early that the detector pipeline has no valid
measurement of their cores (for example Roman WFI pixels flagged DO_NOT_USE
because they saturated in the first read). The core is then a hole in the
mask surrounded by a bright ring. Two things go wrong for such a star in the
normal Prometheus flow:

1. Detection cannot place a peak on a masked pixel, so the star itself is
   not found. Instead several fragments are detected on the bright ring.
2. The fit radius (about one PSF FWHM) contains no unmasked pixels, so the
   star cannot be fit even when it is detected.

This module finds those holes from the mask, replaces the ring fragments with
one source at the hole's center, and fits each such star to the unmasked
wings of its PSF with a radius that reaches beyond the hole.
"""

import numpy as np
from astropy.table import Table

# Detection flag bit marking a source placed on a masked (saturated) core.
SATURATED_FLAG = 32


def find_saturated(image, background=None, minpix=4, maxpix=20000, ring_width=2,
                   ring_snr=20.0, min_ring_fraction=0.5):
    """Find stars whose cores are masked holes with a bright border.

    Each connected group of masked pixels is a candidate. It is kept when the
    unmasked pixels in a ring just outside it are bright: the median of
    (data - background) / error in the ring must be at least ``ring_snr``.
    Bad columns, cosmic rays and masked edges fail this test because their
    surroundings are at the sky level, or because the ring has too few usable
    pixels.

    Parameters
    ----------
    image : CCDData
        Image with ``data``, ``error`` and ``mask`` (True = bad pixel).
    background : numpy.ndarray, optional
        Background image (same units as the data). Default is ``image.sky``.
    minpix : int, optional
        Smallest hole, in pixels, to consider. Default is 4.
    maxpix : int, optional
        Largest hole, in pixels, to consider. Larger masked regions (chip
        edges, bleed-trail masks of whole columns) are skipped. Default 20000.
    ring_width : int, optional
        Width of the ring around the hole, in pixels. Default is 2.
    ring_snr : float, optional
        Minimum median S/N per pixel of the ring. Default is 20.
    min_ring_fraction : float, optional
        Minimum fraction of the ring pixels that must be unmasked and finite.
        Default is 0.5.

    Returns
    -------
    sat : astropy.table.Table
        One row per saturated star, with columns ``x``, ``y`` (hole centroid,
        pixels, 0-based), ``nhole`` (masked pixels in the hole), ``rhole``
        (largest distance of a hole pixel from the centroid, pixels),
        ``ring_snr`` (median ring S/N) and ``ring_peak`` (largest
        background-subtracted ring value, data units). Empty if the image has
        no mask.

    Notes
    -----
    The hole centroid is the unweighted mean position of its pixels. For a
    round saturated core this is close to the star's center; the later PSF
    fit refines it from the wings.
    """
    from scipy import ndimage

    columns = ('x', 'y', 'nhole', 'rhole', 'ring_snr', 'ring_peak')
    empty = Table(names=columns, dtype=(float, float, int, float, float, float))
    if image.mask is None:
        return empty
    mask = np.asarray(image.mask) > 0
    if not np.any(mask):
        return empty
    if background is None:
        background = image.sky
    data = np.asarray(image.data, dtype=float) - np.asarray(background, dtype=float)
    error = np.asarray(image.error, dtype=float)
    usable = ~mask & np.isfinite(data) & np.isfinite(error) & (error > 0)

    labels, nlabel = ndimage.label(mask)
    if nlabel == 0:
        return empty
    sizes = np.bincount(labels.ravel(), minlength=nlabel + 1)
    slices = ndimage.find_objects(labels)
    structure = np.ones((3, 3), bool)
    rows = []
    ny, nx = mask.shape
    for label in range(1, nlabel + 1):
        if sizes[label] < minpix or sizes[label] > maxpix:
            continue
        sly, slx = slices[label - 1]
        # Pad the box so the ring fits inside it.
        y0, y1 = max(sly.start - ring_width, 0), min(sly.stop + ring_width, ny)
        x0, x1 = max(slx.start - ring_width, 0), min(slx.stop + ring_width, nx)
        hole = labels[y0:y1, x0:x1] == label
        grown = ndimage.binary_dilation(hole, structure=structure, iterations=ring_width)
        ring = grown & ~hole
        nring = np.count_nonzero(ring)
        good = ring & usable[y0:y1, x0:x1]
        ngood = np.count_nonzero(good)
        if nring == 0 or ngood < max(4, min_ring_fraction * nring):
            continue
        snr = data[y0:y1, x0:x1][good] / error[y0:y1, x0:x1][good]
        median_snr = float(np.median(snr))
        if median_snr < ring_snr:
            continue
        hy, hx = np.nonzero(hole)
        xc, yc = hx.mean() + x0, hy.mean() + y0
        rhole = float(np.max(np.hypot(hx + x0 - xc, hy + y0 - yc)))
        rows.append((xc, yc, int(sizes[label]), rhole, median_snr,
                     float(np.max(data[y0:y1, x0:x1][good]))))
    if not rows:
        return empty
    return Table(rows=rows, names=columns, dtype=(float, float, int, float, float, float))


def kill_radius(sat, fwhm, kill=2.0):
    """Radius around each saturated star inside which detections are fragments.

    Parameters
    ----------
    sat : astropy.table.Table
        Output of :func:`find_saturated`.
    fwhm : float
        PSF FWHM in pixels.
    kill : float, optional
        Extra radius beyond the hole, in units of the FWHM. Default is 2.

    Returns
    -------
    radius : numpy.ndarray
        Radius in pixels for each row of ``sat``.
    """
    return np.asarray(sat['rhole'], dtype=float) + kill * float(fwhm)


def suppress_fragments(objects, sat, fwhm, kill=2.0):
    """Remove detections that are fragments of a saturated star's ring.

    Parameters
    ----------
    objects : astropy.table.Table
        Detection catalog with ``x`` and ``y`` columns (pixels).
    sat : astropy.table.Table
        Output of :func:`find_saturated`.
    fwhm : float
        PSF FWHM in pixels.
    kill : float, optional
        Detections within ``rhole + kill * fwhm`` of a hole centroid are
        removed. Default is 2.

    Returns
    -------
    kept : astropy.table.Table
        ``objects`` without the fragments.
    nremoved : int
        Number of detections removed.

    Notes
    -----
    Real neighbors inside the kill radius are removed too. In
    :func:`prometheus.prometheus.run` with ``iterdet > 0`` the residual image
    (with the saturated star subtracted) is searched again with a smaller
    kill radius, so neighbors outside rhole + 1 FWHM can still be found.
    """
    if len(sat) == 0 or len(objects) == 0:
        return objects, 0
    radius = kill_radius(sat, fwhm, kill)
    dx = np.asarray(objects['x'], dtype=float)[:, None] - np.asarray(sat['x'], dtype=float)[None, :]
    dy = np.asarray(objects['y'], dtype=float)[:, None] - np.asarray(sat['y'], dtype=float)[None, :]
    inside = np.any(dx**2 + dy**2 <= radius[None, :]**2, axis=1)
    return objects[~inside], int(np.count_nonzero(inside))


def as_detections(sat, template, fwhm):
    """Turn saturated stars into rows shaped like a detection catalog.

    Parameters
    ----------
    sat : astropy.table.Table
        Output of :func:`find_saturated`.
    template : astropy.table.Table
        Detection catalog whose columns the new rows must have (the output
        of :func:`prometheus.detection.detect`).
    fwhm : float
        PSF FWHM in pixels, used for the shape columns.

    Returns
    -------
    rows : astropy.table.Table
        Same columns as ``template`` plus a boolean ``satstar`` column (True)
        and ``satrhole``, the hole radius in pixels.
        Shape columns describe a round source of the given FWHM, ``flags`` has
        bit :data:`SATURATED_FLAG` set, ``peak`` is the brightest ring value
        and ``snr_detect`` is the ring S/N.
    """
    n = len(sat)
    sigma = float(fwhm) / 2.35482
    values = {
        'x': np.asarray(sat['x'], float), 'y': np.asarray(sat['y'], float),
        'a': np.full(n, sigma), 'b': np.full(n, sigma), 'theta': np.zeros(n),
        'npix': np.asarray(sat['nhole'], int),
        'xmin': np.floor(sat['x'] - sat['rhole']).astype(int),
        'xmax': np.ceil(sat['x'] + sat['rhole']).astype(int),
        'ymin': np.floor(sat['y'] - sat['rhole']).astype(int),
        'ymax': np.ceil(sat['y'] + sat['rhole']).astype(int),
        'flags': np.full(n, SATURATED_FLAG, int),
        'peak': np.asarray(sat['ring_peak'], float),
        'xpeak': np.rint(sat['x']).astype(int), 'ypeak': np.rint(sat['y']).astype(int),
        'fwhm': np.full(n, float(fwhm)), 'snr_detect': np.asarray(sat['ring_snr'], float),
        'cxx': np.full(n, 1 / sigma**2), 'cyy': np.full(n, 1 / sigma**2), 'cxy': np.zeros(n),
    }
    rows = Table()
    for name in template.colnames:
        column = template[name]
        if name in values:
            rows[name] = np.asarray(values[name]).astype(column.dtype)
        else:
            # Columns we have no value for (flux estimates, thresholds,
            # per-iteration counters) are zero; aperture photometry and the
            # PSF fit fill in what the output needs.
            rows[name] = np.zeros(n, dtype=column.dtype)
    rows['satstar'] = np.ones(n, bool)
    rows['satrhole'] = np.asarray(sat['rhole'], float)
    return rows


def wing_amplitudes(psf, image, cat, fitradius, background=None):
    """Linear PSF amplitudes from the unmasked pixels around each star.

    Parameters
    ----------
    psf : PSF object
        Prometheus PSF model; ``psf(x, y, [amp, xc, yc])`` evaluates it.
    image : CCDData
        Image with ``data``, ``error`` and ``mask``.
    cat : astropy.table.Table
        Stars with ``x`` and ``y`` (pixels, 0-based).
    fitradius : array_like
        Radius in pixels of the pixels to use for each star.
    background : numpy.ndarray, optional
        Background image. Default is ``image.sky``.

    Returns
    -------
    amp : numpy.ndarray
        Weighted least-squares amplitude of a unit-amplitude PSF at the given
        position, from the unmasked pixels within ``fitradius``. Zero where
        no pixels are usable.
    """
    if background is None:
        background = image.sky
    data = np.asarray(image.data, dtype=float) - np.asarray(background, dtype=float)
    error = np.asarray(image.error, dtype=float)
    usable = np.isfinite(data) & np.isfinite(error) & (error > 0)
    if image.mask is not None:
        usable &= ~(np.asarray(image.mask) > 0)
    ny, nx = data.shape
    radius = np.broadcast_to(np.asarray(fitradius, dtype=float), (len(cat),))
    amp = np.zeros(len(cat))
    for i, (xc, yc) in enumerate(zip(cat['x'], cat['y'])):
        r = radius[i]
        x0, x1 = max(int(np.floor(xc - r)), 0), min(int(np.ceil(xc + r)) + 1, nx)
        y0, y1 = max(int(np.floor(yc - r)), 0), min(int(np.ceil(yc + r)) + 1, ny)
        y, x = np.mgrid[y0:y1, x0:x1]
        keep = ((x - xc)**2 + (y - yc)**2 <= r**2) & usable[y0:y1, x0:x1]
        if np.count_nonzero(keep) < 3:
            continue
        model = np.asarray(psf(x[keep], y[keep], [1.0, float(xc), float(yc)]), dtype=float).ravel()
        weight = 1.0 / error[y0:y1, x0:x1][keep]**2
        denominator = np.sum(weight * model**2)
        if denominator > 0:
            amp[i] = max(np.sum(weight * model * data[y0:y1, x0:x1][keep]) / denominator, 0.0)
    return amp


def fit_saturated(psf, image, cat, fitradius, recenter=True, verbose=False):
    """Fit saturated stars one at a time to the unmasked wings of their PSF.

    Each star is fit with the sequential fitter in a cutout around it, using
    its own fit radius. Masked pixels (the saturated core) are excluded by the
    fitter. Neighbors are not fit here: pass an image with their model
    already subtracted to account for them.

    Parameters
    ----------
    psf : PSF object
        Prometheus PSF model.
    image : CCDData
        Image to fit (the full frame; cutouts are made here).
    cat : astropy.table.Table
        Saturated stars with ``id``, ``x`` and ``y``.
    fitradius : array_like
        Fit radius in pixels for each star.
    recenter : bool, optional
        Fit the centroids. Default is True.
    verbose : bool, optional
        Verbose output. Default is False.

    Returns
    -------
    out : astropy.table.Table
        Fit results in the order of ``cat`` (the columns of
        :func:`prometheus.allfit.fit`).
    model : numpy.ndarray
        Full-frame model image of the saturated stars (no sky).
    """
    from astropy.table import vstack
    from . import allfit
    from .ccddata import BoundingBox

    ny, nx = image.shape
    radius = np.broadcast_to(np.asarray(fitradius, dtype=float), (len(cat),))
    amp = wing_amplitudes(psf, image, cat, radius)
    model = np.zeros(image.shape)
    results = []
    half = psf.npix // 2
    for i in range(len(cat)):
        one = Table(cat[i:i + 1])
        keep = [c for c in ('id', 'x', 'y') if c in one.colnames]
        one = one[keep]
        one['amp'] = [amp[i]]
        # The cutout holds the whole PSF footprint so the model and the
        # sky annulus are complete.
        size = int(np.ceil(max(radius[i], half))) + 2
        xc, yc = int(np.rint(one['x'][0])), int(np.rint(one['y'][0]))
        bbox = BoundingBox(max(xc - size, 0), min(xc + size + 1, nx),
                           max(yc - size, 0), min(yc + size + 1, ny))
        cutout = image[bbox.slices]
        out, starmodel, _ = allfit.fit(psf, cutout, one, method='sequential',
                                       fitradius=float(radius[i]), recenter=recenter,
                                       verbose=verbose)
        model[starmodel.bbox.slices] += np.asarray(starmodel.data)
        results.append(out)
    return vstack(results), model


# ---------------------------------------------------------------------------
# Forced (multi-exposure) photometry
# ---------------------------------------------------------------------------

def exposure_holes(info, ring_snr=20.0):
    """Find the saturated stars of one forced-photometry exposure.

    Parameters
    ----------
    info : dict
        One entry of :func:`prometheus.forced.getimageinfo`, with ``file``
        (the image FITS file), ``wcs`` and ``psf``.
    ring_snr : float, optional
        Minimum median S/N of the ring around a masked hole (see
        :func:`find_saturated`). Default is 20.

    Returns
    -------
    holes : astropy.table.Table
        The :func:`find_saturated` columns plus ``ra`` and ``dec`` (deg) of
        each hole centroid, ``rhole_arcsec`` (hole radius in arcsec) and
        ``fwhm_arcsec`` (the exposure's PSF FWHM in arcsec).
    """
    from astropy.wcs.utils import proj_plane_pixel_scales
    from .ccddata import CCDData

    image = CCDData.read(info['file'])
    holes = find_saturated(image, ring_snr=ring_snr)
    scale = float(np.mean(proj_plane_pixel_scales(info['wcs'].celestial))) * 3600  # arcsec/px
    if len(holes):
        ra, dec = info['wcs'].all_pix2world(np.asarray(holes['x']), np.asarray(holes['y']), 0)
    else:
        ra = dec = np.zeros(0)
    holes['ra'] = np.asarray(ra, dtype=float)
    holes['dec'] = np.asarray(dec, dtype=float)
    holes['rhole_arcsec'] = np.asarray(holes['rhole'], dtype=float) * scale
    holes['fwhm_arcsec'] = np.full(len(holes), float(info['psf'].fwhm()) * scale)
    return holes


def merge_holes(holelists, match_arcsec=0.5):
    """Combine the saturated stars found in several exposures into one list.

    Parameters
    ----------
    holelists : list of astropy.table.Table
        Output of :func:`exposure_holes` for each exposure.
    match_arcsec : float, optional
        Holes closer than this (plus the larger of the two hole radii) are
        the same star. Default is 0.5 arcsec.

    Returns
    -------
    stars : astropy.table.Table
        One row per saturated star with ``ra``, ``dec`` (deg; mean of its
        holes), ``rhole_arcsec`` and ``fwhm_arcsec`` (largest over the
        exposures) and ``nexp`` (number of exposures where it is saturated).
    """
    names = ('ra', 'dec', 'rhole_arcsec', 'fwhm_arcsec', 'nexp')
    stars = {name: [] for name in names}
    for holes in holelists:
        for h in holes:
            found = -1
            if stars['ra']:
                ra0, dec0 = np.asarray(stars['ra']), np.asarray(stars['dec'])
                sep = np.hypot((ra0 - h['ra']) * np.cos(np.radians(h['dec'])), dec0 - h['dec']) * 3600
                limit = match_arcsec + np.maximum(np.asarray(stars['rhole_arcsec']), h['rhole_arcsec'])
                best = int(np.argmin(sep))
                if sep[best] < limit[best]:
                    found = best
            if found < 0:
                for name, value in zip(names, (h['ra'], h['dec'], h['rhole_arcsec'],
                                               h['fwhm_arcsec'], 1)):
                    stars[name].append(float(value) if name != 'nexp' else value)
            else:
                n = stars['nexp'][found]
                # Running mean position; largest hole and PSF width.
                stars['ra'][found] += (h['ra'] - stars['ra'][found]) / (n + 1)
                stars['dec'][found] += (h['dec'] - stars['dec'][found]) / (n + 1)
                stars['rhole_arcsec'][found] = max(stars['rhole_arcsec'][found], h['rhole_arcsec'])
                stars['fwhm_arcsec'][found] = max(stars['fwhm_arcsec'][found], h['fwhm_arcsec'])
                stars['nexp'][found] = n + 1
    return Table(stars, names=names, dtype=(float, float, float, float, int))


def clean_master(master, stars, kill=2.0, core=0.5):
    """Replace ring fragments around saturated stars with one master source.

    Every master source within ``rhole + core * fwhm`` of a saturated star
    is removed, and one source is added at the saturated star's position.
    Sources that came only from joint detection (recognized by a finite
    ``joint_snr``) are also removed out to ``rhole + kill * fwhm``, since
    the joint significance map has the same ring fragments as single
    images. Catalog seeds in that zone are kept: they come from
    single-image runs, which already suppress fragments.

    Parameters
    ----------
    master : astropy.table.Table
        Master source list with ``ra`` and ``dec`` (deg).
    stars : astropy.table.Table
        Output of :func:`merge_holes`.
    kill : float, optional
        Outer radius for removing joint-only detections, in FWHM beyond the
        hole. Default is 2.
    core : float, optional
        Radius for removing any source, in FWHM beyond the hole. Default
        is 0.5.

    Returns
    -------
    master : astropy.table.Table
        Cleaned copy with a boolean ``satstar`` column (True for the added
        saturated stars).
    nremoved : int
        Number of master sources removed.
    """
    master = master.copy()
    master['satstar'] = np.zeros(len(master), dtype=bool)
    if not len(stars) or not len(master):
        return master, 0
    ra, dec = np.asarray(master['ra'], float), np.asarray(master['dec'], float)
    joint = (np.isfinite(np.asarray(master['joint_snr'], float))
             if 'joint_snr' in master.colnames else np.zeros(len(master), bool))
    drop = np.zeros(len(master), dtype=bool)
    best_amp = np.zeros(len(stars))
    for k, s in enumerate(stars):
        sep = np.hypot((ra - s['ra']) * np.cos(np.radians(s['dec'])), dec - s['dec']) * 3600
        inner = sep < s['rhole_arcsec'] + core * s['fwhm_arcsec']
        outer = joint & (sep < s['rhole_arcsec'] + kill * s['fwhm_arcsec'])
        if 'amp' in master.colnames and np.any(inner):
            best_amp[k] = np.nanmax(np.asarray(master['amp'], float)[inner])
        drop |= inner | outer
    nremoved = int(drop.sum())
    master = master[~drop]
    # One source per saturated star; other columns take neutral values.
    from astropy.table import vstack
    add = Table()
    for name in master.colnames:
        col = master[name]
        if name == 'ra':
            add[name] = np.asarray(stars['ra'])
        elif name == 'dec':
            add[name] = np.asarray(stars['dec'])
        elif name == 'satstar':
            add[name] = np.ones(len(stars), dtype=bool)
        elif name == 'amp':
            add[name] = best_amp
        elif col.dtype.kind == 'f':
            add[name] = np.full(len(stars), np.nan if name not in ('flux',) else 0.0)
        elif col.dtype.kind in 'iu':
            add[name] = np.zeros(len(stars), dtype=col.dtype)
        elif col.dtype.kind == 'b':
            add[name] = np.zeros(len(stars), dtype=bool)
        else:
            add[name] = np.full(len(stars), '', dtype=col.dtype)
        if getattr(col, 'unit', None) is not None:
            add[name].unit = col.unit
    add['satrhole_arcsec'] = np.asarray(stars['rhole_arcsec'])
    master['satrhole_arcsec'] = np.full(len(master), np.nan)
    master = vstack([master, add], join_type='exact')
    if 'objid' in master.colnames:
        master['objid'] = np.arange(1, len(master) + 1)
    return master, nremoved


def forced_radii(holes, x, y, satstar, base, fwhm, satwing=3.0, match=1.5):
    """Per-source fitting radius in one exposure, larger for saturated stars.

    Parameters
    ----------
    holes : astropy.table.Table or None
        This exposure's :func:`exposure_holes` output (pixel ``x``, ``y``,
        ``rhole``).
    x, y : numpy.ndarray
        Source pixel positions in this exposure.
    satstar : numpy.ndarray of bool
        Which sources are saturated stars in the master list.
    base : float
        Normal fitting radius in pixels.
    fwhm : float
        PSF FWHM in pixels.
    satwing : float, optional
        Wing radius beyond the hole, in FWHM. Default is 3.
    match : float, optional
        A saturated star uses a hole whose centroid is within
        ``rhole + match`` pixels. Default is 1.5.

    Returns
    -------
    radius : float or numpy.ndarray
        ``base`` (a scalar) when no source needs a larger radius, else one
        radius per source in pixels. A saturated star that is not saturated
        in this exposure keeps ``base``.
    """
    if holes is None or not len(holes) or not np.any(satstar):
        return base
    radius = np.full(len(x), float(base))
    hx, hy = np.asarray(holes['x'], float), np.asarray(holes['y'], float)
    hr = np.asarray(holes['rhole'], float)
    for i in np.flatnonzero(satstar):
        d = np.hypot(hx - x[i], hy - y[i])
        j = int(np.argmin(d))
        if d[j] < hr[j] + match:
            radius[i] = max(base, hr[j] + satwing * fwhm)
    if np.all(radius == base):
        return base
    return radius
