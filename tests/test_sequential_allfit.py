import numpy as np
import pytest
from astropy.table import Table

from prometheus import allfit, groupfit, models
from prometheus.ccddata import CCDData


@pytest.mark.parametrize("recenter", [False, True])
def test_sequential_recovers_blended_stars(monkeypatch, recenter):
    def unexpected_groupfit(*args, **kwargs):
        pytest.fail("Sequential allfit should not call groupfit.fit")

    monkeypatch.setattr(groupfit, "fit", unexpected_groupfit)
    psf = models.PSFGaussian([1.2, 1.3, 0.1], npix=17)
    y, x = np.mgrid[:36, :36]
    truth = [(110., 15.2, 16.1), (72., 18.1, 16.4), (47., 17.1, 19.3)]
    data = np.full(x.shape, 30.)
    for star in truth:
        data += psf(x, y, star)
    cat = Table(rows=[(i, amp * 0.8, sx + 0.1 * recenter, sy - 0.1 * recenter)
                      for i, (amp, sx, sy) in enumerate(truth, start=1)],
                names=("id", "amp", "x", "y"))
    cat["group_id"] = 1
    mask = (x == 16) & (y == 16)
    image = CCDData(data, error=np.ones_like(data), mask=mask)
    results, model, sky = allfit.fit(
        psf, image, cat, method="sequential", fitradius=5,
        recenter=recenter, maxiter=35, minpercdiff=0.001, reskyiter=0,
    )
    for col, expected in zip(("amp", "x", "y"), np.asarray(truth).T):
        np.testing.assert_allclose(results[col], expected, atol=0.2 if col == "amp" else 0.005)
    assert np.all(np.isfinite(results["amp_error"]))
    assert np.max(results["chisq"]) < 0.01
    np.testing.assert_allclose(model.data[~mask], (data - 30)[~mask], atol=0.2)
    # allfit reports sky only inside the group cutout.
    fitted = (np.asarray(sky) > 0) & ~mask
    assert np.any(fitted)
    np.testing.assert_allclose((model.data + sky)[fitted], data[fitted], atol=0.2)


@pytest.mark.parametrize("binned", [False, True])
def test_native_sequential_sweep_matches_python(binned):
    from prometheus import groupfit_cpp

    if groupfit_cpp.sequential_sweep is None:
        pytest.skip("C++ sequential sweep is unavailable")

    psf = models.PSFMoffat([1.2, 1.4, 0.1, 2.5], npix=15, binned=binned)
    y, x = np.mgrid[:24, :24]
    truth = [(85., 2.2, 10.1), (60., 5.1, 10.4)]
    data = 25. + 0.05 * np.sin(x + y)
    for star in truth:
        data += psf(x, y, star)
    cat = Table({"amp": [75., 55.], "x": [2.2, 5.05], "y": [10.05, 10.5]})
    image = CCDData(data, error=0.8 + 0.02 * x, mask=(x == 4) & (y == 10))
    fitter = allfit._SequentialFitter(psf, image, cat, fitradius=4)
    fitter.freezepars[1] = True
    original = fitter.pars.copy()
    bounds = fitter.mkbounds(original, image.shape, xoff=2)
    order = np.arange(2)
    fit_pixels = [
        np.intersect1d(
            np.searchsorted(fitter.ind1, np.ravel_multi_index((sy, sx), image.shape)),
            footprint, assume_unique=True,
        )
        for sx, sy, footprint in zip(fitter.xlist0, fitter.ylist0, fitter.invindexlist)
    ]
    residual = fitter.imflatten - fitter.skyflatten - fitter.modelflatten
    original_residual = residual.copy()
    weights = 1 / fitter.errflatten**2
    parameters, updated, change = groupfit_cpp.sweep(
        fitter, order, fit_pixels, residual, weights, bounds,
    )
    np.testing.assert_array_equal(fitter.pars, original)
    np.testing.assert_array_equal(residual, original_residual)
    reference_change = fitter._sweep_python(
        order, fit_pixels, residual, weights, np.sqrt(weights), bounds,
    )
    np.testing.assert_allclose(parameters, fitter.pars, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(updated, residual, atol=1e-11)
    np.testing.assert_allclose(change, reference_change, atol=1e-10)


def test_sequential_recovers_zero_initial_amplitude():
    psf = models.PSFGaussian(npix=15)
    y, x = np.mgrid[:24, :24]
    data = 25. + psf(x, y, [50., 11.2, 11.4])
    image = CCDData(data, error=np.ones_like(data))
    cat = Table({"amp": [0.], "x": [11.2], "y": [11.4]})
    cat["group_id"] = 1
    result, _, _ = allfit.fit(
        psf, image, cat, method="sequential", fitradius=4,
        maxiter=40, minpercdiff=0.001, reskyiter=0,
    )
    np.testing.assert_allclose(result["amp"], [50.], atol=0.01)


def test_groupfit_rejects_sequential_method():
    cat = Table({"x": [8.], "y": [8.]})
    with pytest.raises(ValueError, match="currently supported"):
        groupfit.fit(None, None, cat, method="sequential")
