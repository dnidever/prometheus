import numpy as np
import pytest
from astropy.table import Table

from prometheus import getpsf, models
from prometheus.ccddata import CCDData


pytestmark = pytest.mark.skipif(
    getpsf.profile_psf_stars is None, reason="C++ PSF profiling is unavailable",
)


def test_robust_psf_recovers_shape_with_cosmic_rays_and_bad_pixels():
    rng = np.random.default_rng(328)
    shape = (93, 93)
    data = rng.normal(40., 0.8, shape)
    mask = np.zeros(shape, dtype=bool)
    truth = models.PSFGaussian([1.65, 1.25, 0.38], npix=17)
    catalog = []
    for iy in (18, 42, 66):
        for ix in (18, 42, 66):
            xc, yc, amp = ix + 0.18, iy - 0.32, rng.uniform(160, 250)
            bbox = truth.starbbox((xc, yc), shape, truth.radius)
            data[bbox.slices] += truth(pars=[amp, xc, yc], bbox=bbox)
            if ix == 18:
                data[iy - 1, ix + 2] += 900
            mask[iy + 1, ix + 1] = True
            data[iy + 1, ix + 1] = 1e5
            data[iy - 2, ix - 2] = np.nan
            catalog.append((amp * 0.9, xc + 0.1, yc - 0.1))
    cat = Table(rows=catalog, names=("amp", "x", "y"))
    image = CCDData(data, error=np.full(shape, 0.8), mask=mask, sky=np.full(shape, 40.))

    initial = models.PSFGaussian([1.5, 1.1, 0.1], npix=17)
    psf, parameters, errors, measured, _ = getpsf.fitpsf(
        initial, image, cat, fitradius=5, robust=True,
    )
    np.testing.assert_allclose(parameters, truth.params, atol=0.012)
    np.testing.assert_allclose(psf.params, parameters)
    assert np.all(np.isfinite(errors))
    np.testing.assert_allclose(measured["x"], cat["x"] - 0.1, atol=0.035)
    np.testing.assert_allclose(measured["y"], cat["y"] + 0.1, atol=0.035)


def test_robust_psf_can_fit_binned_moffat():
    shape = (84, 84)
    truth = models.PSFMoffat([1.7, 1.35, 0.25, 2.5], npix=19, binned=True)
    data = np.full(shape, 24.)
    stars = [(170., 16.3, 18.4), (220., 40.1, 20.6), (160., 61.3, 19.1),
             (195., 21.2, 52.25), (150., 43.1, 50.2), (185., 63.4, 49.1)]
    for amp, x, y in stars:
        bbox = truth.starbbox((x, y), shape, truth.radius)
        data[bbox.slices] += truth(pars=[amp, x, y], bbox=bbox)
    image = CCDData(data, error=np.ones(shape), sky=np.full(shape, 24.))
    catalog = Table(rows=stars, names=("amp", "x", "y"))
    initial = models.PSFMoffat([1.6, 1.3, 0.15, 2.3], npix=19, binned=True)

    _, parameters, _, _ = getpsf.getpsf(
        initial, image, catalog, fitradius=6.0, robust=True,
    )
    np.testing.assert_allclose(parameters, truth.params, atol=0.006)
