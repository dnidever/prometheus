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
