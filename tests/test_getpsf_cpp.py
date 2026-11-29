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


def test_getpsf_uses_aligned_stack_to_seed_robust_fit(monkeypatch):
    truth = models.PSFGaussian([1.85, 1.30, 0.3], npix=19)
    initial = models.PSFGaussian([0.9, 0.65, 0.0], npix=19)
    y, x = np.mgrid[:76, :78]
    stars = [(140., 18.2, 18.4), (230., 48.1, 20.7), (150., 21.3, 48.25),
             (190., 49.45, 50.2)]
    data = np.full(x.shape, 12.)
    mask = np.zeros_like(data, dtype=bool)
    for amp, xc, yc in stars:
        data += truth(x, y, [amp, xc, yc])
    for _, xc, yc in stars[:2]:
        iy, ix = round(yc), round(xc) + 1
        data[iy, ix] = 1e6
        mask[iy, ix] = True
    image = CCDData(data, error=np.ones_like(data), sky=np.full_like(data, 12.), mask=mask)
    catalog = Table(rows=stars, names=("amp", "x", "y"))
    seeds = []
    fitpsf = getpsf.fitpsf

    def record_seed(psf, *args, **kwargs):
        seeds.append(psf.params.copy())
        return fitpsf(psf, *args, **kwargs)

    monkeypatch.setattr(getpsf, "fitpsf", record_seed)
    _, final, _, _ = getpsf.getpsf(initial, image, catalog, fitradius=6, robust=True)

    assert len(seeds) == 1
    np.testing.assert_allclose(seeds[0], truth.params, atol=0.23)
    np.testing.assert_allclose(final, truth.params, atol=0.008)


def test_mask_aware_starcube_excludes_pixels_affected_by_invalid_input():
    data = np.ones((15, 15))
    mask = np.zeros_like(data, dtype=bool)
    data[7, 8] = 1e8
    mask[7, 8] = True
    image = CCDData(data, sky=np.zeros_like(data), mask=mask)
    cat = Table({"amp": [1.], "x": [7.3], "y": [7.4]})

    cube = getpsf.starcube(cat, image, npix=7, mask_aware=True)
    assert np.isnan(cube[3, 3, 0])
    assert np.count_nonzero(np.isfinite(cube)) > 20
    np.testing.assert_allclose(cube[np.isfinite(cube)], 1.0)


def test_compact_alignment_matches_full_stamps():
    rng = np.random.default_rng(25)
    data = rng.normal(25, 3, (43, 46))
    mask = np.zeros(data.shape, dtype=bool)
    mask[3, 4] = True
    image = CCDData(data, sky=np.full_like(data, 25), mask=mask)
    stars = Table({"x": [3.25, 26.5], "y": [3.1, 23.45], "amp": [100., 140.]})

    full = getpsf.starcube(stars, image, npix=31, mask_aware=True)
    crop = getpsf.starcube(stars, image, npix=31, mask_aware=True, aligned_radius=5)
    np.testing.assert_array_equal(crop, full[10:21, 10:21])


def test_native_empirical_stack_handles_masks_and_zero_mad(monkeypatch):
    cube = np.ones((7, 7, 6))
    cube[3, 3, :] = [2., 2., 2., 2., 900., np.nan]
    cube[3, 4, :] = np.nan
    cube[3, 2, :] = -2.5
    native, rejected, rms = getpsf.mkempirical(cube, lookup=True)
    assert native[3, 3] == 2
    assert native[3, 2] == -2.5
    assert native[3, 4] == 0
    assert native[0, 0] == 0
    np.testing.assert_array_equal(rejected, [0, 0, 0, 0, 1, 0])
    assert rms[4] > rms[0]

    monkeypatch.setattr(getpsf, "collapse_psf_stack", None)
    with np.errstate(invalid="ignore", divide="ignore"):
        with pytest.warns(RuntimeWarning, match="All-NaN slice"):
            reference, ref_rejected, ref_rms = getpsf.mkempirical(cube, lookup=True)
    np.testing.assert_allclose(native, reference)
    np.testing.assert_array_equal(rejected, ref_rejected)
    np.testing.assert_allclose(rms, ref_rms)


def test_native_median_stack_preserves_missing_pixels():
    cube = np.ones((3, 4, 5))
    cube[1, 1, :] = [1., 3., 7., np.nan, np.nan]
    cube[2, 2, :] = np.nan
    stack, _, _ = getpsf.collapse_psf_stack(cube, True)
    assert stack[1, 1] == 3
    assert np.isnan(stack[2, 2])
