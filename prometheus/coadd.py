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

from ._joint_detection import _TILE, _footprint, _sampled_projection
from .ccddata import CCDData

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


def _stack_visit(image, data, variance, grid, bounds, planes, projection, method, weight,
                 resample):
    valid = np.isfinite(data) & np.isfinite(variance) & (variance > 0)
    if image.mask is not None:
        valid &= ~image.mask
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
            coefficient = weight / noise if method == 'ivar' else weight
            dst = np.s_[y:y + len(ys), x:x + len(xs)]
            planes[0][dst][usable] += coefficient * values
            planes[1][dst][usable] += coefficient
            planes[2][dst][usable] += coefficient**2 * noise
            planes[3][dst][usable] += 1


def coadd(exposures, *, method='ivar', projection='spline', resampling='bilinear',
          output_wcs=None,
          shape=None, center=None, pixel_scale=None, rotation=0., weights=None,
          flux_scales=None, subtract_sky=False, return_coverage=False,
          max_pixels=50_000_000):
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

    Returns a CCDData with propagated errors and a mask for zero coverage.
    Set return_coverage=True to also receive the contributing exposure count.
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
    unit = None
    for (source, weight, scale), (lo, hi) in zip(active, bounds):
        tile = np.maximum(lo, 0), np.minimum(hi, shape[::-1])
        if np.any(tile[0] >= tile[1]):
            continue
        image = _read_exposure(source)
        if unit is None:
            unit = image.unit
        conversion = image.unit.to(unit) * scale
        data = (image.data - image.sky if subtract_sky else image.data) * conversion
        variance = np.square(image.error * conversion)
        if resample is _native_lanczos3:
            # Convert each visit once for the contiguous native kernel.
            data = np.ascontiguousarray(data, dtype=float)
            variance = np.ascontiguousarray(variance, dtype=float)
        _stack_visit(image, data, variance, grid, tile, planes, projection, method, weight, resample)
    signal, total_weight, variance = planes[:3]
    covered = coverage > 0
    if method != 'sum':
        np.divide(signal, total_weight, out=signal, where=covered)
        np.divide(variance, np.square(total_weight), out=variance, where=covered)
    error = np.sqrt(variance)
    error[~covered] = 1.e30
    stacked = CCDData(signal, error=error, mask=~covered, wcs=grid, unit=unit,
                      meta=grid.to_header(relax=True))
    return (stacked, coverage) if return_coverage else stacked
