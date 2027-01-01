"""Tests for stars whose saturated cores are masked (prometheus.saturated)."""

import numpy as np
import pytest

from prometheus import prometheus as pm
from prometheus import saturated
from prometheus.ccddata import CCDData

SIGMA = 1.5        # Gaussian PSF sigma, pixels
SATX, SATY = 100.3, 99.6
SATFLUX = 4.0e6    # flux of the saturated star (data units)
HOLE = 3.2         # radius of the masked core, pixels


def _field(seed=4, saturate=True, shape=(200, 200), noise=2.0):
    """Synthetic field: 88 isolated stars, one saturated star and a neighbor.

    Parameters
    ----------
    seed : int, optional
        Random seed for positions, fluxes and noise.
    saturate : bool, optional
        Mask the saturated star's core. Default is True.
    shape : tuple of int, optional
        Image shape (ny, nx).
    noise : float, optional
        Gaussian noise per pixel (data units).

    Returns
    -------
    image : CCDData
        Image with error, mask and a zero sky.
    truth : numpy.ndarray
        (n, 3) array of x, y, flux for the stars; row 0 is the saturated star.
    """
    rng = np.random.default_rng(seed)
    truth = [(SATX, SATY, SATFLUX), (SATX + 9.0, SATY + 2.0, 3.0e4)]
    while len(truth) < 90:
        x, y = rng.uniform(8, shape[1] - 8, 2)
        if all(np.hypot(x - t[0], y - t[1]) > (25 if i == 0 else 9) for i, t in enumerate(truth)):
            truth.append((x, y, 10**rng.uniform(3.0, 5.0)))
    truth = np.array(truth)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    data = np.zeros(shape)
    for x, y, f in truth:
        data += f / (2 * np.pi * SIGMA**2) * np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * SIGMA**2))
    error = np.sqrt(noise**2 + np.maximum(data, 0) / 10.0)
    data += rng.normal(0, 1, shape) * error
    mask = np.zeros(shape, bool)
    if saturate:
        core = np.hypot(xx - SATX, yy - SATY) <= HOLE
        mask |= core
        data[core] = 0.0
    error = np.where(mask, 1e30, error)
    return CCDData(data, error=error, mask=mask, sky=np.zeros(shape)), truth


def test_find_saturated_finds_only_the_bright_hole():
    image, _ = _field()
    # A bad column and a small masked spot on sky must not count.
    image.mask[10:40, 20] = True
    image.mask[180:183, 180:183] = True
    sat = saturated.find_saturated(image)
    assert len(sat) == 1
    assert abs(sat['x'][0] - SATX) < 0.5 and abs(sat['y'][0] - SATY) < 0.5
    assert HOLE - 1 < sat['rhole'][0] < HOLE + 1


def test_suppress_fragments_keeps_far_sources():
    image, _ = _field()
    sat = saturated.find_saturated(image)
    from astropy.table import Table
    objects = Table({'x': [SATX + 3.5, SATX - 4.0, SATX + 9.0], 'y': [SATY, SATY + 1.0, SATY + 2.0]})
    kept, nremoved = saturated.suppress_fragments(objects, sat, fwhm=2.35 * SIGMA, kill=1.0)
    assert nremoved == 2
    assert len(kept) == 1 and kept['x'][0] == pytest.approx(SATX + 9.0)


def _nearby(cat, x, y, radius):
    return np.hypot(np.asarray(cat['x']) - x, np.asarray(cat['y']) - y) < radius


@pytest.mark.parametrize('detmethod', ['peaks'])
def test_run_recovers_saturated_star(detmethod):
    image, truth = _field()
    out, model, sky, psf = pm.run(image, psfname='gaussian', detmethod=detmethod, ndetsigma=4,
                                  iterdet=1, satstars=True, verbose=False)
    near = _nearby(out, SATX, SATY, 6.0)
    # One source for the saturated star and none on its ring.
    assert np.count_nonzero(near) == 1
    row = out[near][0]
    assert bool(row['satstar'])
    assert abs(row['x'] - SATX) < 0.2 and abs(row['y'] - SATY) < 0.2
    assert row['psfflux'] == pytest.approx(SATFLUX, rel=0.05)
    # The neighbor 9 px away is still found and measured.
    neighbor = _nearby(out, truth[1, 0], truth[1, 1], 1.0)
    assert np.count_nonzero(neighbor) == 1
    assert out['psfflux'][neighbor][0] == pytest.approx(truth[1, 2], rel=0.1)


def test_run_without_satstars_fragments_the_ring():
    image, _ = _field()
    out, *_ = pm.run(image, psfname='gaussian', detmethod='peaks', ndetsigma=4,
                     iterdet=1, satstars=False, verbose=False)
    near = _nearby(out, SATX, SATY, 6.0)
    centered = _nearby(out, SATX, SATY, 1.0)
    # The old behavior: fragments on the ring, nothing at the center.
    assert np.count_nonzero(near) >= 2 or np.count_nonzero(centered) == 0
