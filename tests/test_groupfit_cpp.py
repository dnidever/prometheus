import numpy as np
import pytest
from astropy.table import Table

from prometheus import groupfit, groupfit_cpp, models, models_cpp
from prometheus.ccddata import CCDData


pytestmark = pytest.mark.skipif(
    not models_cpp.available(), reason="C++ model extension is not built"
)


@pytest.mark.parametrize("psf_class", list(groupfit_cpp._psf_types()))
@pytest.mark.parametrize("binned", [False, True])
def test_group_model_and_jacobian_match_python_assembly(monkeypatch, psf_class, binned):
    psf = psf_class(npix=13, binned=binned)
    cat = Table({"amp": [100., 60., 40.], "x": [1.2, 4.3, 14.2],
                 "y": [4.1, 5.2, 15.7]})
    mask = np.zeros((25, 25), dtype=bool)
    mask[5, 4] = True
    image = CCDData(np.full(mask.shape, 20.), error=np.ones(mask.shape), mask=mask)
    fitter = groupfit.GroupFitter(psf, image, cat, fitradius=4)
    fitter.pars[-1] = 1.7
    fitter.freezepars[1] = True
    fitter.freezepars[6:9] = True
    fitter.freezestars[2] = True

    def evaluate(allparams, trim):
        pars = fitter.pars if allparams else fitter.pars[fitter.freepars]
        args = (None, *pars)
        options = dict(allparams=allparams, trim=trim)
        model = fitter.model(*args, **options)
        used = fitter.usepix.copy()
        combined_model, jacobian = fitter.jac(*args, retmodel=True, **options)
        np.testing.assert_array_equal(fitter.usepix, used)
        np.testing.assert_allclose(fitter.jac(*args, **options), jacobian)
        return model, combined_model, jacobian, used

    cases = [(True, False), (False, True)]
    assert groupfit_cpp.assemble(
        fitter, fitter.pars, np.arange(fitter.nstars), model=True, jacobian=True
    ) is not None
    actual = [evaluate(*case) for case in cases]
    monkeypatch.setattr(groupfit_cpp, "assemble", lambda *args, **kwargs: None)
    for values, case in zip(actual, cases):
        for result, reference in zip(values, evaluate(*case)):
            np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-12)


def test_lookup_and_empirical_psfs_use_python():
    psf = models.PSFGaussian()
    psf.lookup = object()
    fitter = type("Fitter", (), {"psf": psf})()
    assert groupfit_cpp.assemble(fitter, None, None, model=True, jacobian=True) is None
    fitter.psf = models.PSFEmpirical(np.ones((7, 7)), npix=7)
    assert groupfit_cpp.assemble(fitter, None, None, model=True, jacobian=True) is None


def test_missing_group_extension_uses_python(monkeypatch):
    monkeypatch.setattr(groupfit_cpp, "group_model_jacobian", None)
    assert groupfit_cpp.assemble(None, None, None, model=True, jacobian=True) is None


@pytest.mark.parametrize("method,recenter", [("qr", True), ("htcen", True), ("htcen", False)])
def test_end_to_end_blended_fit(monkeypatch, method, recenter):
    psf = models.PSFGaussian([1.2, 1.4, 0.1], npix=17)
    y, x = np.mgrid[:32, :32]
    data = 30. + psf(x, y, [100., 15.1, 14.8]) + psf(x, y, [70., 18.3, 14.2])
    cat = Table({"id": [1, 2], "amp": [95., 65.], "x": [15., 18.5],
                 "y": [15., 14.]})

    def fit():
        image = CCDData(data.copy(), error=np.ones_like(data))
        return groupfit.fit(
            psf, image, cat.copy(), method=method, recenter=recenter,
            fitradius=5, nofreeze=True,
        )

    actual, actual_model, actual_sky = fit()
    monkeypatch.setattr(groupfit_cpp, "assemble", lambda *args, **kwargs: None)
    monkeypatch.setattr(groupfit_cpp, "line_search_costs", None)
    expected, expected_model, expected_sky = fit()
    for column in ("amp", "x", "y", "sky", "chisq"):
        np.testing.assert_allclose(actual[column], expected[column], atol=1e-9)
    np.testing.assert_allclose(actual_model.data, expected_model.data, atol=1e-9)
    np.testing.assert_allclose(actual_sky, expected_sky, atol=1e-9)
    if not recenter:
        np.testing.assert_array_equal(actual["x"], cat["x"])
        np.testing.assert_array_equal(actual["y"], cat["y"])


@pytest.mark.parametrize("trim", [False, True])
@pytest.mark.parametrize("binned", [False, True])
def test_amplitude_fit_with_frozen_stars_and_amplitudes(monkeypatch, trim, binned):
    psf = models.PSFGaussian([1.2, 1.4, 0.1], npix=15, binned=binned)
    cat = Table({"amp": [100., 60., 20.], "x": [1.2, 14.3, 16.1],
                 "y": [4.1, 12.2, 13.2]})
    data = np.full((24, 24), 25.)
    fitter = groupfit.GroupFitter(
        psf, CCDData(data, error=np.ones_like(data)), cat, fitradius=4
    )
    fitter.freezepars[:3] = True
    fitter.freezestars[0] = True
    fitter.freezepars[3] = True
    # Fully frozen stars have already been removed from the residual image.
    fitter.pars[-1] = 2.5
    fitter.resflatten[:] = fitter.skyflatten + fitter.pars[-1]
    for star, amplitude in [(1, 60.), (2, 45.)]:
        pars = fitter.starpars[star].copy()
        pars[0] = amplitude
        pixels = fitter.invindexlist[star]
        fitter.resflatten[pixels] += psf(fitter.xlist[star], fitter.ylist[star], pars)

    native = fitter.ampfit(trim=trim)
    monkeypatch.setattr(groupfit_cpp, "group_model_jacobian", None)
    np.testing.assert_allclose(native, fitter.ampfit(trim=trim), atol=1e-10)
    np.testing.assert_allclose(native, [60., 45.], atol=1e-10)
    np.testing.assert_array_equal(fitter.staramp, [100., 60., 20.])


def test_native_line_search_costs_match_numpy():
    rng = np.random.default_rng(12)
    flux, first, midpoint, last = rng.normal(size=(4, 500))
    weights = rng.uniform(0.1, 2, size=500)
    expected = [np.sum((flux - trial)**2 * weights)
                for trial in (first, midpoint, last)]
    np.testing.assert_allclose(
        groupfit_cpp.line_search_costs(flux, weights, first, midpoint, last),
        expected, rtol=1e-13,
    )


def test_covariance_matches_dense_weighting():
    psf = models.PSFGaussian([1.2, 1.4, 0.1], npix=13)
    y, x = np.mgrid[:24, :24]
    cat = Table({"amp": [90., 60.], "x": [9.2, 12.4], "y": [9.1, 10.2]})
    data = 25. + 0.05 * np.sin(x + y)
    for star in cat:
        data += psf(x, y, [star["amp"], star["x"], star["y"]])
    image = CCDData(data, error=0.5 + 0.03 * (x + y))
    fitter = groupfit.GroupFitter(psf, image, cat, fitradius=4)
    fitter.pars[-1] = 0.4
    jac = fitter.jac(None, *fitter.pars, allparams=True)
    model = fitter.model(None, *fitter.pars, allparams=True)
    errors = fitter.errflatten
    residual = fitter.imflatten - fitter.skyflatten - model
    hessian = jac.T @ (np.diag(errors**-2) @ jac)
    scale = np.sum((residual / errors)**2) / (fitter.ntotpix - len(fitter.pars))

    np.testing.assert_allclose(fitter.cov(), np.linalg.inv(hessian) * scale,
                               rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("binned", [False, True])
def test_native_centroids_with_frozen_coordinates(monkeypatch, binned):
    psf = models.PSFMoffat([1.2, 1.4, 0.1, 2.5], npix=15, binned=binned)
    y, x = np.mgrid[:24, :24]
    stars = [(95., 1.2, 7.3), (60., 4.3, 8.1), (30., 7.1, 8.8),
             (40., 15.1, 17.1)]
    data = 25. + 0.05 * np.sin(x + y)
    for star in stars:
        data += psf(x, y, star)
    mask = (x == 4) & (y == 8)
    image = CCDData(data, error=np.ones_like(data), mask=mask)
    cat = Table(rows=[(amp, xc + 0.05, yc - 0.05) for amp, xc, yc in stars],
                names=("amp", "x", "y"))
    fitter = groupfit.GroupFitter(psf, image, cat, fitradius=4)
    fitter.freeze(fitter.pars.copy(), np.array(
        [False, True, False, False, False, True,
         False, True, True, True, True, True, False]
    ))
    active = np.flatnonzero(fitter.freestars)
    residual = fitter.resflatten - fitter.skyflatten - fitter.pars[-1]
    assert groupfit_cpp.assemble(
        fitter, fitter.pars, active, centroid_residual=residual
    ) is not None
    actual_x, actual_y = fitter.centroid()
    assert actual_x[0] == cat["x"][0]
    assert actual_y[1] == cat["y"][1]
    assert actual_x[2] == cat["x"][2]
    assert actual_y[2] == cat["y"][2]
    monkeypatch.setattr(groupfit_cpp, "group_model_jacobian", None)
    np.testing.assert_allclose(
        (actual_x, actual_y), fitter.centroid(), rtol=1e-12, atol=1e-12
    )


def test_native_centroid_declines_singular_update():
    psf = models.PSFGaussian(npix=13)
    data = np.full((18, 18), 25.)
    image = CCDData(data, error=np.ones_like(data))
    cat = Table({"amp": [0.], "x": [8.3], "y": [8.1]})
    fitter = groupfit.GroupFitter(psf, image, cat, fitradius=4)
    residual = fitter.resflatten - fitter.skyflatten
    assert groupfit_cpp.assemble(
        fitter, fitter.pars, np.array([0]), centroid_residual=residual
    ) is None
