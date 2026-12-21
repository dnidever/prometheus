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
from scipy.ndimage import binary_dilation, label, maximum_filter, uniform_filter

from ._joint_detection import _TILE, _footprint, _sampled_projection
from .ccddata import CCDData
from .sky import nativesky

try:
    from ._models_cpp import resample_lanczos3 as _native_lanczos3
except ImportError:
    _native_lanczos3 = None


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


def _trail_mask(direct, grow, min_length=80, elongation=2.5):
    """Widen long, straight groups of rejected pixels (satellite or aircraft trails).

    Each 8-connected group of direct outliers at least min_length pixels long
    and elongation times longer than wide (width measured as a uniform band,
    sqrt(12) times the rms across the major axis) is replaced by a band along its
    major axis, widened by grow pixels on each side and at both ends, which
    covers the faint wings of the trail.
    """
    labels, count = label(direct, structure=np.ones((3, 3), dtype=bool))
    band = np.zeros(direct.shape, dtype=bool)
    if count == 0:
        return band
    sizes = np.bincount(labels.ravel())
    yy = xx = None
    for k in np.nonzero(sizes >= min_length)[0]:
        if k == 0:
            continue
        ys, xs = np.nonzero(labels == k)
        cy, cx = ys.mean(), xs.mean()
        evals, evecs = np.linalg.eigh(np.cov(np.vstack([xs - cx, ys - cy])))
        minor = max(evals[0], 1. / 12)
        ux, uy = evecs[:, 1]
        along = (xs - cx) * ux + (ys - cy) * uy
        length = np.ptp(along)
        if length < min_length or length < elongation * np.sqrt(12. * minor):
            continue
        if yy is None:
            yy, xx = np.indices(direct.shape)
        a = (xx - cx) * ux + (yy - cy) * uy
        p = (yy - cy) * ux - (xx - cx) * uy
        band |= ((np.abs(p) <= 2. * np.sqrt(minor) + grow)
                 & (a >= along.min() - grow) & (a <= along.max() + grow))
    return band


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
        # Measure the reference above the overall sky, so smooth bright light
        # (galaxies, nebulae) is tolerated like stars and only sharp, single-visit
        # excesses are rejected.
        # Only light at least 3 sigma above the reference noise counts, so noise
        # peaks on blank sky do not raise the threshold.
        level = reference - np.median(reference[has_ref]) - 3. * np.sqrt(reference_var)
        peak = maximum_filter(np.where(has_ref, level, -np.inf), size=3)
        tolerance = fraction * np.clip(np.where(has_ref, peak, 0.), 0., None)
    return has_ref, reference, reference_var, tolerance


def _basis(idx, width, frame, nterms):
    """Background-model terms at flat coarse-grid indices: 1, then (x, y) offsets.

    frame is (x center, y center, scale) in coarse pixels, so the slope terms
    are of order one across the visit and the constant is its mean level.
    """
    terms = [np.ones(idx.size)]
    if nterms > 1:
        cx, cy, s = frame
        terms += [(idx % width - cx) / s, (idx // width - cy) / s]
    return np.array(terms)


def _solve_offsets(samples, overlaps, linked, weight, size, counts, width, frames, nterms):
    """Direct weighted least-squares background terms for the linked visits.

    Minimizes sum w (value - model_visit - sky_pixel)^2 over overlapping pixels,
    where model_visit is a constant (nterms=1) or a plane (nterms=3) in the
    visit's frame (see _basis). Eliminating the sky gives
    (F^T W F - A^T diag(1/W_pix) A) t = b, a square system with nterms
    unknowns per visit. The solve is repeated with samples clipped at 5 robust
    sigma from the current model, so stars and cosmic rays that differ between
    visits barely pull it. Returns an (n_visit, nterms) array.
    """
    from scipy import sparse
    n, K = len(samples), nterms
    srow, svis, sw, sx, sf = [], [], [], [], []
    for v, ((idx, values, wts), overlap) in enumerate(zip(samples, overlaps)):
        if linked[v]:
            srow.append(idx[overlap]); svis.append(np.full(overlap.sum(), v))
            sw.append(wts[overlap]); sx.append(values[overlap])
            sf.append(_basis(idx[overlap], width, frames[v], K))
    srow, svis, sw, sx = (np.concatenate(a) for a in (srow, svis, sw, sx))
    sf = np.concatenate(sf, axis=1)            # (K, n_sample) basis values
    nsamp = srow.size
    # F maps the n * K terms to the samples: entry (s, v K + k) = f_k at sample s.
    sid = np.tile(np.arange(nsamp), K)
    cols = (svis[None, :] * K + np.arange(K)[:, None]).ravel()
    F = sparse.csr_matrix((sf.ravel(), (sid, cols)), shape=(nsamp, n * K))
    P = sparse.csr_matrix((sw, (srow, np.arange(nsamp))), shape=(size, nsamp))  # weighted sample -> pixel sum
    W = np.bincount(srow, sw, minlength=size)
    invWv = 1. / np.maximum(W, 1e-300)
    A = P @ F                                   # (pixels, terms): sum of w f per pixel
    M = (F.T @ sparse.diags(sw) @ F - A.T @ sparse.diags(invWv) @ A).toarray()
    # A tiny ridge pins the free level of each isolated group; a stronger one on
    # the slopes keeps poorly constrained planes (narrow overlaps) near zero.
    scale = max(np.abs(np.diag(M)).max(), 1e-300)
    ridge = np.full(n * K, 1.e-8 * scale)
    if K > 1:
        slope = np.arange(n * K) % K != 0
        ridge[slope] += 1.e-3 * np.repeat(np.bincount(svis, sw, minlength=n), K)[slope]
    M[np.diag_indices(n * K)] += ridge
    # The count-weighted mean of each term is zero: a common level or slope is
    # indistinguishable from the sky itself.
    c = np.where(linked, counts, 0.)
    gauge = np.zeros((K, n * K))
    for k in range(K):
        gauge[k, k::K] = scale * c / c.sum()
    lhs = np.vstack([M, gauge])
    terms = np.zeros(n * K)
    for _ in range(3):
        # clip samples more than 5 robust sigma from the current model (stars and
        # cosmic rays that differ between visits), then solve again
        model = F @ terms
        sky = (P @ (sx - model)) * invWv
        resid = sx - model - sky[srow]
        mad = 1.4826 * np.median(np.abs(resid))
        xc = sx if mad == 0 else model + sky[srow] + np.clip(resid, -5 * mad, 5 * mad)
        b = F.T @ (sw * xc) - A.T @ ((P @ xc) * invWv)
        terms = np.linalg.lstsq(lhs, np.concatenate([b, np.zeros(K)]), rcond=None)[0]
    terms = terms.reshape(n, K)
    terms[~linked] = 0.
    return terms


def _match_offsets(samples, steps, tolerance, width=1, order=0):
    """Solve for additive per-visit background models that equalize overlaps.

    samples holds (flat pixel index, value, weight) arrays for each visit on a
    coarse grid of the given width. The model is a constant per visit
    (order=0) or a plane (order=1). It is first solved directly by weighted
    least squares (each pixel's sky is a free parameter, eliminated in the
    normal equations), which removes offsets shared by large groups of visits
    that local updates are slow to correct. The constant terms are then
    refined robustly: each iteration moves every visit halfway toward the
    median difference from the weighted mean of the other visits that overlap
    it. The mean of each term is removed so the overall sky is unchanged.

    Returns an (n_visit, 1 + 2 * order) array of terms and each visit's frame
    (x center, y center, scale) in coarse pixels; see _basis.
    """
    K = 1 + 2 * order
    frames = []
    for idx, _, _ in samples:
        if idx.size:
            x, y = idx % width, idx // width
            frames.append((x.mean(), y.mean(), max(x.std(), y.std(), 1.)))
        else:
            frames.append((0., 0., 1.))
    terms = np.zeros((len(samples), K))
    if len(samples) < 2:
        return terms, frames
    size = 1 + max((int(idx.max()) for idx, _, _ in samples if idx.size), default=0)
    weight = np.zeros(size)
    for idx, _, wts in samples:
        weight += np.bincount(idx, wts, minlength=size)
    overlaps = [weight[idx] - wts > 1.e-12 * weight[idx] for idx, _, wts in samples]
    # Only visits that overlap others are matched; the rest keep their level.
    linked = np.array([overlap.sum() >= 25 for overlap in overlaps])
    if linked.sum() < 2:
        return terms, frames
    counts = np.array([idx.size for idx, _, _ in samples], dtype=float)
    terms = _solve_offsets(samples, overlaps, linked, weight, size, counts, width, frames, K)
    models = [terms[v] @ _basis(idx, width, frames[v], K) for v, (idx, _, _) in enumerate(samples)]
    for _ in range(steps):
        signal = np.zeros(size)
        for (idx, values, wts), model in zip(samples, models):
            signal += np.bincount(idx, wts * (values - model), minlength=size)
        update = np.zeros(len(samples))
        for v, ((idx, values, wts), model, overlap) in enumerate(zip(samples, models,
                                                                   overlaps)):
            if not linked[v]:
                continue
            others = weight[idx][overlap] - wts[overlap]
            reference = (signal[idx][overlap] - (wts * (values - model))[overlap]) / others
            update[v] = .5 * np.median((values - model)[overlap] - reference)
        update[linked] -= np.average(update[linked], weights=counts[linked])
        terms[:, 0] += update
        models = [model + u for model, u in zip(models, update)]
        if np.max(np.abs(update)) < tolerance:
            break
    return terms, frames


def coadd(exposures, *, method='ivar', projection='spline', resampling='bilinear',
          output_wcs=None,
          shape=None, center=None, pixel_scale=None, rotation=0., weights=None,
          flux_scales=None, subtract_sky=False, sky_box_size=None,
          reject_outliers=False, outlier_nsigma=5., outlier_fraction=2.,
          outlier_grow=2, outlier_sides='positive', outlier_smooth=0, trail_grow=0,
          match_background=False, match_order=0,
          match_binning=8, match_iterations=30, return_coverage=False,
          return_rejected=False, return_offsets=False, max_pixels=50_000_000):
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
    local peak of the reference above its median level (counting only light
    at least 3 sigma above the reference noise), then grows the
    rejected area by outlier_grow pixels. The fractional term keeps the cores
    of stars from sharper visits and keeps smooth bright light, such as galaxy
    disks, when flux scales differ slightly; the grow covers Lanczos ringing. Where
    every contribution to a pixel is rejected, the least deviant one is
    kept, so rejection never opens holes. Use outlier_sides='both' to also
    reject pixels below the reference. Set outlier_smooth to a box size in
    pixels (e.g. 9) to also reject areas whose mean excess over the box is
    above outlier_nsigma, measured as a robust z-score among the box means
    of that visit's tile (so correlated noise from resampling and small sky
    differences do not trigger it), which catches faint,
    wide artefacts such as the wings of satellite trails. Set trail_grow to a
    width in pixels (e.g. 40) to widen long, straight groups of outliers
    (at least 80 pixels long and 2.5 times longer than wide, within each
    256-pixel output tile) by that much on
    each side and at both ends, removing trail wings that are too faint
    to detect. Pixels covered by one visit are not tested.
    Rejection resamples every visit twice.

    Set match_background=True to remove a constant offset from each visit so
    that overlapping visits agree, which removes seams between detectors and
    exposures. The visits are resampled onto a grid binned by match_binning
    pixels. The offsets are solved directly by robust weighted least squares,
    with each pixel's sky a free parameter, then refined from the median
    difference between each visit and the others that overlap it (at most
    match_iterations steps). Set match_order=1 to fit a plane to each visit
    instead of a constant, which also removes gradients within a detector,
    such as scattered light; poorly constrained slopes are damped toward zero.
    The mean of each term over the visits is zero, so the overall sky level
    is kept; combine with subtract_sky to set it. Matching reads every visit
    once more.

    Returns a CCDData with propagated errors and a mask for zero coverage.
    Set return_coverage=True to also receive the count of contributing
    exposures, return_rejected=True for the count of rejected visit pixels,
    and return_offsets=True for the background offset removed from each
    input exposure (in output units), in that order after the stack. With
    match_order=1 the offsets are an (n, 3) array: the level at the visit's
    center and its slopes per output pixel in x and y.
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
                                and index(outlier_grow) >= 0 and index(outlier_smooth) >= 0
                                and index(trail_grow) >= 0):
        raise ValueError('Outlier nsigma must be positive, fraction and grow nonnegative')
    if sky_box_size is not None:
        _mesh_size(sky_box_size)
    if match_background and not (index(match_binning) >= 1 and index(match_iterations) >= 1):
        raise ValueError('match_binning and match_iterations must be positive integers')
    if match_order not in (0, 1):
        raise ValueError('match_order must be 0 (constant) or 1 (plane)')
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
    positions = [i for i, weight in enumerate(weights) if weight > 0]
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
    for position, (source, weight, scale), (lo, hi), geometry in zip(positions, active, bounds,
                                                                      geometries):
        tile = np.maximum(lo, 0), np.minimum(hi, shape[::-1])
        if not np.any(tile[0] >= tile[1]):
            visits.append([source, weight, scale, tile, 0., position, geometry])
    extremes = None
    if reject_outliers:
        extremes = [[np.full(shape, -np.inf, dtype=np.float32), np.zeros(shape, np.float32),
                     np.zeros(shape, np.float32)],
                    [np.full(shape, np.inf, dtype=np.float32), np.zeros(shape, np.float32),
                     np.zeros(shape, np.float32)]]
    unit = None
    offsets = np.zeros(n) if match_order == 0 else np.zeros((n, 3))
    step = index(match_binning) if match_background else 1
    if match_background and len(visits) > 1:
        coarse = grid.slice((np.s_[::step], np.s_[::step]))
        coarse_shape = tuple(-(-axis // step) for axis in shape)
        samples, noises = [], []
        for visit in visits:
            source, weight, scale, _, _, _, (wcs, (ny, nx)) = visit
            lo, hi = _footprint(dict(wcs=wcs, nx=nx, ny=ny), coarse)
            tile = np.maximum(lo, 0), np.minimum(hi, coarse_shape[::-1])
            idx, vals, wts = [], [], []
            if not np.any(tile[0] >= tile[1]):
                image, data, variance, unit = _prepare_visit(source, scale, unit, subtract_sky,
                                                             sky_box_size, _bilinear)
                for dst, usable, values, noise in _visit_tiles(image, data, variance, coarse,
                                                               tile, projection, _bilinear):
                    rows, cols = np.nonzero(usable)
                    idx.append((rows + dst[0].start) * coarse_shape[1] + cols + dst[1].start)
                    vals.append(values)
                    wts.append(1. / noise if method == 'ivar' else np.full(len(values), 1.))
                    noises.append(np.sqrt(noise))
            samples.append(tuple(np.concatenate(a) if a else np.empty(0, dtype)
                                 for a, dtype in ((idx, np.int64), (vals, float), (wts, float))))
        tolerance = 1.e-3 * (np.median(np.concatenate(noises)) if noises else 1.)
        terms, frames = _match_offsets(samples, index(match_iterations), tolerance,
                                       coarse_shape[1], match_order)
        for visit, term, frame in zip(visits, terms, frames):
            if match_order == 0:
                visit[4] = term[0]
                offsets[visit[5]] = term[0]
            else:
                visit[4] = (term, frame)
                # level at the visit's center and slopes per output pixel in x and y
                offsets[visit[5]] = (term[0], term[1] / (frame[2] * step),
                                     term[2] / (frame[2] * step))
        del samples

    def contributions():
        nonlocal unit
        for source, weight, scale, tile, offset, _, _ in visits:
            image, data, variance, unit = _prepare_visit(source, scale, unit, subtract_sky,
                                                         sky_box_size, resample)
            for dst, usable, values, noise in _visit_tiles(image, data, variance, grid, tile,
                                                           projection, resample):
                coefficient = weight / noise if method == 'ivar' else np.full(len(values), weight)
                if isinstance(offset, tuple):
                    # A plane: evaluate it at each output pixel, in coarse-grid units.
                    term, (cx, cy, s) = offset
                    rows, cols = np.nonzero(usable)
                    model = (term[0] + term[1] * ((cols + dst[1].start) / step - cx) / s
                             + term[2] * ((rows + dst[0].start) / step - cy) / s)
                    yield dst, usable, values - model, noise, coefficient
                else:
                    yield dst, usable, values - offset, noise, coefficient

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
            if outlier_smooth > 1:
                # Mean excess over a box, in units of its own noise, flags faint
                # extended artefacts such as the wings of satellite trails.
                tested = np.zeros(usable.shape)
                tested[usable] = has_ref[dst][usable]
                z = np.zeros(usable.shape)
                z[usable] = (excess + outlier_nsigma * sigma) / sigma * tested[usable]
                count = uniform_filter(tested, outlier_smooth, mode='constant') * outlier_smooth**2
                mean = uniform_filter(z, outlier_smooth, mode='constant') * outlier_smooth**2
                significance = np.divide(mean, np.sqrt(count), out=np.zeros_like(mean),
                                         where=count >= .5 * outlier_smooth**2)
                # Resampling correlates neighbouring pixels and input errors are
                # not exact, so rescale to a robust z-score within the tile.
                valid = (count >= .5 * outlier_smooth**2) & (tested > 0)
                if valid.sum() > 100:
                    values_ = significance[valid]
                    center = np.median(values_)
                    spread = 1.4826 * np.median(np.abs(values_ - center))
                    if spread > 0:
                        significance = (significance - center) / spread
                broad = (significance > outlier_nsigma) & valid
                excess = np.where(broad[usable], np.maximum(excess, 1.e-6 * sigma), excess)
                direct |= broad
            if not direct.any():
                accumulate(dst, usable, values, noise, coefficient)
                continue
            flagged = direct
            if outlier_grow > 0:
                flagged = binary_dilation(direct, structure=grow,
                                          iterations=outlier_grow) & usable
            trail = None
            if trail_grow > 0:
                trail = _trail_mask(direct, trail_grow) & usable & ~flagged
                flagged = flagged | trail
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
            if trail is not None and trail.any():
                # Trail wings are less suspect than the trail itself.
                severity[trail] = severity[direct].min()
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
    extras = (([coverage] if return_coverage else []) + ([rejected] if return_rejected else [])
              + ([offsets] if return_offsets else []))
    return (stacked, *extras) if extras else stacked
