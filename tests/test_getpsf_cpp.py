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


@pytest.mark.parametrize("mismatch", [False, True])
def test_auto_lookup_measures_residual_flux_on_psf_stars(mismatch):
    rng = np.random.default_rng(190)
    shape = (104, 104)
    y, x = np.indices(shape)
    gaussian = models.PSFGaussian([1.45, 1.30, 0.3], npix=17)
    initial = gaussian.copy()
    image_data = 30. + rng.normal(0., 0.5, shape)
    rows = []
    for yc in (18., 41., 64., 87.):
        for xc in (18., 47., 76.):
            xc, yc_star = xc + rng.uniform(-0.35, 0.35), yc + rng.uniform(-0.35, 0.35)
            amp = rng.uniform(1800., 2600.)
            image_data += gaussian(x, y, [amp, xc, yc_star])
            if mismatch:
                image_data += 0.28 * gaussian(x, y, [amp, xc + 2.1, yc_star + 1.0])
            rows.append((amp, xc, yc_star))
    mask = np.zeros(shape, dtype=bool)
    mask[18, 18] = True
    image_data[18, 18] = 1e7
    image = CCDData(image_data, error=np.full(shape, 0.5), mask=mask,
                    sky=np.full(shape, 30.))
    stars = Table(rows=rows, names=('amp', 'x', 'y'))

    psf, _, _, measured = getpsf.getpsf(initial, image, stars, lookup="auto",
                                        fitradius=4, robust=True)
    assert psf.haslookup == mismatch
    assert measured.meta["PSFLKUSE"] == mismatch
    assert measured.meta["PSFLKN"] == len(stars)
    if mismatch:
        assert psf.lookup._korder == 1
        assert measured.meta["PSFLKPRE"] - measured.meta["PSFLKPOS"] >= 0.5
        assert measured.meta["PSFLKFR"] >= 2 / 3
    else:
        _, _, _, small = getpsf.getpsf(initial, image, stars[:4], lookup="auto",
                                       fitradius=4, robust=True)
        assert small.meta["PSFLKWHY"] == "too few PSF stars"


@pytest.mark.parametrize("kind,shape", [
    ('gaussian', [1.6, 1.2, 0.35]),
    ('moffat', [2.3, 1.7, 0.4, 1.65]),
    ('penny', [1.45, 1., 0.7, 0.25, 4.]),
])
def test_automatic_analytic_model_selection(kind, shape, monkeypatch):
    rng = np.random.default_rng(802)
    y, x = np.indices((128, 128))
    data = 30. + rng.normal(0, 0.55, x.shape)
    truth = models.psfmodel(kind, shape, npix=23)
    stars = []
    for iy in (20, 48, 76, 104):
        for ix in (20, 60, 100):
            xc, yc = [ix, iy] + rng.uniform(-0.4, 0.4, size=2)
            amp = rng.uniform(3000., 4200.)
            data += truth(x, y, [amp, xc, yc])
            stars.append((amp * 0.95, xc + 0.11, yc - 0.08))
    catalog = Table(rows=stars, names=('amp', 'x', 'y'))
    image = CCDData(data, error=np.full(x.shape, 0.55), sky=np.full(x.shape, 30.))
    seed = models.PSFGaussian([1.5, 1.1, 0.3], npix=23)
    scoring_models = []
    score = getpsf._score_psf_stars

    def record_scoring(psf, *args):
        scoring_models.append(type(psf))
        return score(psf, *args)

    monkeypatch.setattr(getpsf, '_score_psf_stars', record_scoring)
    model, _, _, measured = getpsf.getpsf(seed, image, catalog, fitradius=7,
                                           model_auto=True, lookup='auto')
    assert type(model) is type(truth)
    assert measured.meta['PSFMOD'] == kind
    assert measured.meta['PSFMN'] == len(stars)
    assert {'PSFMGAUS', 'PSFMMOFF', 'PSFMPEN'} <= measured.meta.keys()
    # Only the separate lookup decision scores the individual stars.
    assert scoring_models == [type(truth), type(truth)]
    assert measured.meta['PSFLKMOD'] == 'auto'
    assert not model.haslookup

    if kind == 'penny':
        fitpsf = getpsf.fitpsf

        def widen_candidate(psf, *args, **kwargs):
            result = fitpsf(psf, *args, **kwargs)
            if type(psf) is models.PSFPenny:
                result[0].params = [1.45, 1., 0.7, 0.75, 45.]
            return result

        monkeypatch.setattr(getpsf, 'fitpsf', widen_candidate)
        model, _, _, measured = getpsf.getpsf(seed, image, catalog, fitradius=7,
                                               model_auto=True)
        assert type(model) is models.PSFGaussian
        assert measured.meta['PSFMREF'] > measured.meta['PSFMGAUS']


@pytest.mark.parametrize("kind,code,shape", [
    ("gaussian", 1, [1.25, 1.5, 0.23]),
    ("moffat", 2, [2.0, 2.3, 0.16, 2.6]),
    ("penny", 3, [1.15, 1.55, 0.31, 0.17, 3.8]),
    ("gausspow", 4, [1.25, 1.5, 0.23, 1., 1.]),
    ("sersic", 5, [0.78, 1.55, 0.76, 0.21]),
])
def test_profiled_analytic_shape_derivatives(kind, code, shape):
    shape = np.array(shape)
    psf = models.psfmodel(kind, shape, npix=17, binned=True)
    y, x = np.indices((11, 11), dtype=float)
    x, y = x.ravel(), y.ravel()
    star = [160., 5.27, 4.82]
    sky = 3.5
    flux = psf(x, y, star) + sky
    error = np.ones_like(flux)
    seeds = np.array([star])

    def profile(parameters, derivatives=False):
        return getpsf.profile_psf_stars(
            x, y, flux, error, np.array([0, len(x)]), seeds,
            code, parameters, psf.radius, 4, 3.0, derivatives=derivatives,
        )

    residual, fitted, jacobian = profile(shape, derivatives=True)
    np.testing.assert_allclose(residual, 0., atol=1e-8)
    np.testing.assert_allclose(fitted[0], [*star, sky], atol=1e-8)
    numerical = []
    for step in np.eye(len(shape)) * 1e-5:
        numerical.append((profile(shape + step)[0] - profile(shape - step)[0]) / 2e-5)
    np.testing.assert_allclose(jacobian, np.column_stack(numerical), rtol=3e-4, atol=1e-4)


@pytest.mark.parametrize("robust", [False, True])
def test_penny_wing_stays_within_psf_star_fit_radius(robust):
    y, x = np.indices((72, 72))
    truth = models.PSFPenny([1.2, 1., .2, .28, 9.], npix=21)
    seed = truth.copy()
    data = np.full(x.shape, 39.)
    stars = [(700., 18.3, 18.2), (820., 51.6, 18.1),
             (760., 18.1, 51.3), (900., 51.4, 51.2)]
    for star in stars:
        data += truth(x, y, star)
    image = CCDData(data, error=np.ones_like(data), sky=np.full_like(data, 39.))
    catalog = Table(rows=stars, names=('amp', 'x', 'y'))

    fitted, _, _, measured, _ = getpsf.fitpsf(
        seed, image, catalog, fitradius=3.5, robust=robust,
    )
    assert fitted.params[4] <= 3.5
    assert measured.meta['PSFPWMAX'] == 3.5
    assert measured.meta['PSFPWCAP'] == (fitted.params[4] >= 0.999 * 3.5)
    assert seed.params[4] == 9.


def test_detector_lookup_fits_original_pixels_with_subpixel_phases_and_mask():
    rng = np.random.default_rng(81)
    y, x = np.indices((100, 100))
    gaussian = models.PSFGaussian([1.25, 1.05, 0.25], npix=13, binned=True)
    truth = gaussian.copy()
    j, i = np.indices((13, 13)) - 6
    correction = 0.16 * np.exp(-((i - 1.7)**2 + (j + 0.8)**2) / 1.6)
    truth.lookup = models.PSFEmpirical(correction, lookup=True)
    data = 40. + rng.normal(0, 0.6, x.shape)
    mask = np.zeros(x.shape, dtype=bool)
    stars = []
    for sy in (15, 38, 61, 84):
        for sx in (15, 38, 61, 84):
            xc, yc = [sx, sy] + rng.uniform(-0.48, 0.48, 2)
            amp = rng.uniform(2100., 3500.)
            stars.append((amp, xc, yc))
            data += truth(x, y, pars=[amp, xc, yc])
            mask[sy, sx + 2] = True
            data[sy, sx + 2] = 1e8
    image = CCDData(data, error=np.full(x.shape, 0.6), sky=np.full(x.shape, 40.), mask=mask)
    cat = Table(rows=stars, names=('amp', 'x', 'y'))
    estimate = getpsf._detector_lookup(gaussian, image, cat)
    gaussian.lookup = models.PSFEmpirical(estimate, lookup=True)
    for xc, yc in [(7.3, 9.25), (7.55, 9.1)]:
        np.testing.assert_allclose(gaussian(x, y, [1., xc, yc]), truth(x, y, [1., xc, yc]),
                                   atol=0.001)


def test_two_resolution_lookup_round_trips_and_tapers(tmp_path):
    coarse = np.full((13, 13), .04)
    fine = np.full((13, 13), .10)
    lookup = models.CoreLookup(coarse, fine, full_radius=2, outer_radius=3)
    x = np.array([0., 2., 2.5, 3., 3.5])
    y = np.zeros_like(x)
    np.testing.assert_allclose(lookup(x, y, [1., 0., 0.]), [.14, .14, .09, .04, .04])
    _, derivative = lookup(x, y, [2., 0., 0.], deriv=True)
    assert derivative[1][2] > 0

    psf = models.PSFGaussian([1.2, 1.1, .2], npix=13)
    psf.lookup = lookup
    filename = str(tmp_path / 'fine_psf.fits')
    psf.write(filename)
    loaded = models.read(filename)
    assert isinstance(loaded.lookup, models.CoreLookup)
    np.testing.assert_allclose(loaded(x, y, [3., .13, .2]), psf(x, y, [3., .13, .2]))
    np.testing.assert_allclose(loaded.flux_scale(.13, .2), psf.flux_scale(.13, .2))
