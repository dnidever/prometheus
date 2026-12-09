"""Colour composites of aligned images with an asinh stretch (Lupton et al. 2004)."""
from os import fspath

import numpy as np
from scipy.ndimage import distance_transform_edt, grey_dilation, label
from scipy.ndimage import sum as ndi_sum

from .ccddata import CCDData


def _plane(image):
    """Return float data with masked and non-finite pixels set to zero."""
    if isinstance(image, CCDData):
        data = np.array(image.data, dtype=float)
        mask = None if image.mask is None else np.asarray(image.mask, dtype=bool)
    else:
        data = np.array(np.ma.getdata(image), dtype=float)
        mask = np.ma.getmask(image)
        mask = None if mask is np.ma.nomask else np.asarray(mask, dtype=bool)
    if data.ndim != 2:
        raise ValueError('Each band must be a two-dimensional image')
    bad = ~np.isfinite(data)
    if mask is not None:
        bad |= mask
    data[bad] = 0.
    return data, bad


def _fill(planes, bad, radius):
    """Fill masked pixels within radius pixels of good data; return what is still bad.

    A pixel masked in one band but good in another (typically a star core
    that saturated only in the deeper exposures) takes the good band's value
    times the colour of a ring of good pixels around its hole, so it keeps
    its hue. Pixels masked in every band then take the nearest filled value.
    """
    planes = [plane.copy() for plane in planes]
    bad = [mask.copy() for mask in bad]
    if radius <= 0:
        return planes, bad
    original = [mask.copy() for mask in bad]
    good = [~mask for mask in original]
    for k, mask in enumerate(original):
        if not mask.any() or mask.all():
            continue
        labels, count = label(mask)
        # Label a ring of good pixels around each hole with the hole's number.
        ring = grey_dilation(labels, size=7) * (good[k] & ~mask)
        index = np.arange(1, count + 1)
        total = np.zeros(mask.shape)
        weight = np.zeros(mask.shape)
        near = mask & (distance_transform_edt(mask) <= radius)
        for j in range(len(planes)):
            if j == k:
                continue
            both = good[j] & (ring > 0)
            ratio = (ndi_sum(planes[k], ring * both, index)
                     / np.where(ndi_sum(planes[j], ring * both, index) > 0,
                                ndi_sum(planes[j], ring * both, index), np.inf))
            ratio = np.concatenate(([0.], ratio))[labels]
            usable = near & good[j] & (ratio > 0)
            total[usable] += planes[j][usable] * ratio[usable]
            weight[usable] += 1
        coloured = weight > 0
        planes[k][coloured] = total[coloured] / weight[coloured]
        bad[k] = mask & ~coloured
    for k, mask in enumerate(bad):
        if not mask.any() or mask.all():
            continue
        distance, (rows, cols) = distance_transform_edt(mask, return_indices=True)
        fill = mask & (distance <= radius)
        planes[k][fill] = planes[k][rows[fill], cols[fill]]
        bad[k] = mask & ~fill
    return planes, bad


def _robust_sigma(values):
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def rgb_image(red, green, blue, *, scales=(1., 1., 1.), stretch=None, Q=8., minimum=0.,
              noise_level=3., fill_radius=30., filename=None):
    """Make an 8-bit colour image from three aligned bands.

    The bands are CCDData images (for example stacks from ``coadd``) or
    arrays on the same pixel grid, given from the reddest (red channel) to
    the bluest (blue channel), e.g. ``rgb_image(i, r, g)``. Masked and
    non-finite pixels within ``fill_radius`` pixels of good data, such as
    saturated star cores and bleed trails, take the nearest good value in
    their band; larger gaps show as black. Set fill_radius=0 to leave every
    masked pixel black.

    Each band is multiplied by its entry in ``scales`` to balance the
    colours, and ``minimum`` (one value or one per band) is subtracted.
    The mean intensity I of the three bands is mapped through
    asinh(Q I / stretch) / Q, and every channel is scaled by the same
    factor, so colours are preserved and bright regions saturate to their
    true hue instead of white (Lupton et al. 2004, PASP 116, 133).

    ``stretch`` is the intensity where the mapping turns from linear to
    logarithmic. By default it is ``noise_level`` times the robust noise of
    the mean intensity, so the sky noise is just visible. Use a larger
    ``Q`` to show more of the bright end.

    Returns a (rows, columns, 3) uint8 array in the input pixel order (row 0
    first). If ``filename`` is given, also writes the image there with row
    0 at the bottom, as FITS images are displayed; this needs Pillow or
    matplotlib.
    """
    planes, bad = zip(*(_plane(band) for band in (red, green, blue)))
    if not planes[0].shape == planes[1].shape == planes[2].shape:
        raise ValueError('The three bands must have the same shape')
    if not (np.isfinite(fill_radius) and fill_radius >= 0):
        raise ValueError('fill_radius must be nonnegative')
    planes, bad = _fill(planes, bad, fill_radius)
    scales = np.broadcast_to(np.asarray(scales, dtype=float), (3,))
    minimum = np.broadcast_to(np.asarray(minimum, dtype=float), (3,))
    if not (np.all(np.isfinite(scales)) and np.all(scales > 0) and np.all(np.isfinite(minimum))):
        raise ValueError('Scales must be positive and minima finite')
    if not (np.isfinite(Q) and Q > 0):
        raise ValueError('Q must be positive')
    channels = np.stack([(p - m) * s for p, m, s in zip(planes, minimum, scales)])
    blank = np.logical_or.reduce(bad)
    channels[:, blank] = 0.
    intensity = channels.mean(axis=0)
    if stretch is None:
        stretch = noise_level * _robust_sigma(intensity[~blank])
        if not stretch > 0:
            stretch = np.max(np.abs(intensity)) or 1.
    if not (np.isfinite(stretch) and stretch > 0):
        raise ValueError('stretch must be positive')
    factor = np.zeros_like(intensity)
    positive = intensity > 0
    factor[positive] = (np.arcsinh(Q * intensity[positive] / stretch) / Q
                        / intensity[positive])
    channels = np.clip(channels * factor, 0., None)
    # Saturate to the hue of the brightest channel rather than to white.
    peak = channels.max(axis=0)
    over = peak > 1
    channels[:, over] /= peak[over]
    rgb = np.round(np.moveaxis(channels, 0, -1) * 255).astype(np.uint8)
    if filename is not None:
        save_rgb(rgb, filename)
    return rgb


def save_rgb(rgb, filename):
    """Write a (rows, columns, 3) uint8 image, row 0 at the bottom.

    The format follows the file extension, e.g. PNG or JPEG.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected a (rows, columns, 3) uint8 image')
    flipped = np.ascontiguousarray(rgb[::-1])
    try:
        from PIL import Image
    except ImportError:
        try:
            from matplotlib.image import imsave
        except ImportError as exc:
            raise ImportError('Install Pillow or matplotlib (theprometheus[plot]) '
                              'to write image files') from exc
        imsave(fspath(filename), flipped)
    else:
        Image.fromarray(flipped).save(fspath(filename))
