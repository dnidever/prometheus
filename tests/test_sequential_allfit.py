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
        recenter=recenter, maxiter=35, minpercdiff=0.001, reskyiter=0, reactivate=True,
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


def test_sequential_recovers_zero_initial_amplitude(monkeypatch):
    from prometheus import groupfit_cpp

    if groupfit_cpp.sequential_fit is not None:
        def unexpected_python_sweep(*args, **kwargs):
            pytest.fail("An ill-conditioned star must stay in the native fit")

        monkeypatch.setattr(allfit._SequentialFitter, "_sweep_python", unexpected_python_sweep)
        monkeypatch.setattr(allfit._SequentialFitter, "sky", unexpected_python_sweep)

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


def test_sequential_sky_update_handles_centroid_near_image_edge():
    psf = models.PSFGaussian([1.2, 1.2, 0.0], npix=15)
    y, x = np.mgrid[:24, :24]
    data = 25.0 + psf(x, y, [100.0, 11.1, 23.6])
    image = CCDData(data, error=np.ones_like(data))
    cat = Table({"amp": [90.0], "x": [11.1], "y": [23.6], "group_id": [1]})

    catalog, _, _ = allfit.fit(psf, image, cat, method="sequential", reskyiter=1)

    assert np.isfinite(catalog["flux"][0])
    assert catalog["flux"][0] > 0


def test_sequential_errors_use_only_each_stars_pixels(monkeypatch):
    def unexpected_dense_covariance(*args, **kwargs):
        pytest.fail("Sequential fitting must use per-star uncertainties")

    monkeypatch.setattr(groupfit.GroupFitter, "cov", unexpected_dense_covariance)
    psf = models.PSFGaussian([1.2, 1.2, 0.0], npix=15)
    y, x = np.mgrid[:24, :24]
    center = (11.2, 12.3)
    unit_model = psf(x, y, [1.0, *center])
    errors = 1.0 + 0.03 * x
    mask = (x == 11) & (y == 12)
    data = 25.0 + 100.0 * unit_model
    image = CCDData(data, error=errors, mask=mask, sky=np.full(data.shape, 25.0))
    cat = Table({"amp": [100.0], "x": [center[0]], "y": [center[1]], "group_id": [1]})

    result, _, _ = allfit.fit(
        psf, image, cat, method="sequential", fitradius=4, recenter=False,
        reskyiter=0, skyfit=False,
    )

    pixels = ((x - center[0])**2 + (y - center[1])**2 <= 16) & ~mask
    expected = 1 / np.linalg.norm(unit_model[pixels] / errors[pixels])
    assert result["amp_error"][0] == pytest.approx(expected)
    assert result["flux_error"][0] == pytest.approx(expected * psf.flux())
    np.testing.assert_array_equal([result["x_error"][0], result["y_error"][0]], [0, 0])


def test_native_sequential_uncertainties_match_local_python_estimate():
    from prometheus import groupfit_cpp

    if groupfit_cpp.sequential_fit is None:
        pytest.skip("C++ sequential fit is unavailable")
    psf = models.PSFMoffat([1.2, 1.4, 0.1, 2.5], npix=15, binned=True)
    y, x = np.mgrid[:30, :30]
    truth = [80., 15.1, 13.4]
    image = CCDData(25 + psf(x, y, truth), error=0.8 + 0.02 * x,
                    mask=(x == 15) & (y == 13))
    cat = Table({"amp": [70.], "x": [15.0], "y": [13.3]})
    fitter = allfit._SequentialFitter(psf, image, cat, fitradius=4, initialize_sky=False)
    bounds = fitter.mkbounds(fitter.pars, image.shape)

    fitter.sweep_stars(bounds, maxiter=10, minpercdiff=0.01, reskyiter=2)
    native_errors = fitter.parameter_errors()
    del fitter._native_errors

    np.testing.assert_allclose(native_errors, fitter.parameter_errors(), rtol=1e-11)


@pytest.mark.parametrize("nofreeze", [False, True])
@pytest.mark.parametrize("python_fallback", [False, True])
def test_sequential_can_stop_revisiting_an_isolated_converged_star(
    monkeypatch, nofreeze, python_fallback,
):
    if python_fallback:
        monkeypatch.setattr(allfit.groupfit_cpp, "supports_sequential_fit", lambda psf: False)
    psf = models.PSFGaussian([1.2, 1.2, 0.0], npix=15)
    y, x = np.mgrid[:40, :40]
    truth = [[100.0, 10.0, 10.0], [80.0, 29.0, 29.0]]
    data = 25.0 + sum(psf(x, y, star) for star in truth)
    image = CCDData(data, error=np.ones_like(data))
    cat = Table({"amp": [100.0, 16.0], "x": [10., 29.9], "y": [10., 29.],
                 "group_id": [1, 1]})

    result, _, _ = allfit.fit(
        psf, image, cat, method="sequential", fitradius=4,
        reskyiter=0, skyfit=False, minpercdiff=0.01, nofreeze=nofreeze,
    )

    np.testing.assert_allclose(result["amp"], [100., 80.], atol=0.01)
    assert (result["niter"][0] == result["niter"][1]) == nofreeze
    if not nofreeze:
        assert result["niter"][0] == 1


@pytest.mark.parametrize("python_fallback", [False, True])
def test_sequential_convergence_uses_unmasked_pixels_inside_fit_radius(
    monkeypatch, python_fallback,
):
    if python_fallback:
        monkeypatch.setattr(allfit.groupfit_cpp, "supports_sequential_fit", lambda psf: False)
    psf = models.PSFGaussian([2.0, 2.0, 0.0], npix=15)
    y, x = np.mgrid[:40, :40]
    truth = [100.0, 20.0, 20.0]
    stellar_model = psf(x, y, truth)
    data = 25.0 + stellar_model
    data[20, 25] += 1000  # inside PSF footprint, outside fit radius
    data[20, 21] += 1000  # inside fit radius, masked
    mask = (y == 20) & (x == 21)
    image = CCDData(data, error=np.ones_like(data), mask=mask)
    cat = Table({"amp": [16.0], "x": [20.0], "y": [20.0], "group_id": [1]})

    result, model, sky = allfit.fit(
        psf, image, cat, method="sequential", fitradius=3, recenter=False,
        reskyiter=0, skyfit=False,
    )

    assert result["niter"][0] == 1
    fitting = ((x - 20)**2 + (y - 20)**2 <= 3**2) & ~mask
    unit = stellar_model[fitting] / truth[0]
    expected = unit @ (data - sky.data)[fitting] / (unit @ unit)
    np.testing.assert_allclose(result["amp"], [expected], atol=1e-10)
    np.testing.assert_allclose(model.data[20, 25], stellar_model[20, 25] * expected / truth[0])


@pytest.mark.parametrize("python_fallback", [False, True])
def test_sequential_refines_centroid_multiple_times_in_one_visit(monkeypatch, python_fallback):
    if python_fallback:
        monkeypatch.setattr(allfit.groupfit_cpp, "supports_sequential_fit", lambda psf: False)
    psf = models.PSFGaussian([1.2, 1.2, 0.0], npix=15)
    y, x = np.mgrid[:40, :40]
    truth = (100.0, 20.2, 20.4)
    image = CCDData(25.0 + psf(x, y, truth), error=np.ones_like(x, dtype=float))
    cat = Table({"amp": [45.0], "x": [21.1], "y": [20.9], "group_id": [1]})

    def centroid_error(steps):
        result, _, _ = allfit.fit(
            psf, image, cat, method="sequential", fitradius=4,
            maxiter=1, reskyiter=0, skyfit=False, centroid_steps=steps,
        )
        assert result["niter"][0] == 1
        return np.hypot(result["x"][0] - truth[1], result["y"][0] - truth[2])

    first_error = centroid_error(1)
    refined_error = centroid_error(3)
    assert refined_error < min(0.02, first_error / 5)


def test_sequential_centroid_cannot_leave_initial_fitting_circle():
    psf = models.PSFGaussian([1.2, 1.2, 0.0], npix=17)
    y, x = np.mgrid[:40, :40]
    data = 25.0 + psf(x, y, [100.0, 22.1, 20.1])
    image = CCDData(data, error=np.ones_like(x, dtype=float))
    cat = Table({"amp": [50.0], "x": [20.1], "y": [20.1], "group_id": [1]})

    result, _, _ = allfit.fit(
        psf, image, cat, method="sequential", fitradius=2,
        reskyiter=0, skyfit=False, centroid_steps=3,
    )

    assert 1.0 < result["x"][0] - cat["x"][0] <= np.sqrt(2.0) + 1e-12


@pytest.mark.parametrize("python_fallback", [False, True])
def test_sequential_ignores_groups_and_uses_individual_sky_offsets(monkeypatch, python_fallback):
    if python_fallback:
        monkeypatch.setattr(allfit.groupfit_cpp, "supports_sequential_fit", lambda psf: False)

    def unexpected_grouping(*args, **kwargs):
        pytest.fail("Sequential allfit should bypass grouping")

    monkeypatch.setattr(allfit, "DAOGroup", unexpected_grouping)
    psf = models.PSFGaussian([1.2, 1.2, 0.0], npix=15)
    y, x = np.mgrid[:64, :64]
    data = np.full(x.shape, 25.0)
    for xc, yc, offset in [(15, 16, 6.0), (45, 46, -4.0)]:
        data[(x - xc)**2 + (y - yc)**2 <= 10**2] += offset
        data += psf(x, y, [100.0, xc, yc])
    mask = np.zeros_like(x, dtype=bool)
    mask[16, 8:10] = True
    data[mask] = 1e6
    image = CCDData(data, error=np.ones_like(data), mask=mask)
    cat = Table({"amp": [100.0, 100.0], "x": [15.0, 45.0], "y": [16.0, 46.0]})

    out, _, sky = allfit.fit(
        psf, image, cat, method="sequential", recenter=False, reskyiter=0,
    )
    cat["group_id"] = [4, 11]
    labeled, _, _ = allfit.fit(
        psf, image, cat, method="sequential", recenter=False, reskyiter=0,
    )

    np.testing.assert_allclose(out["sky"], [31, 21], atol=1e-4)
    np.testing.assert_allclose(out["amp"], [100, 100], atol=1e-4)
    np.testing.assert_allclose(out["chisq"], 0, atol=1e-8)
    np.testing.assert_array_equal(out["amp"], labeled["amp"])
    np.testing.assert_array_equal(out["group_id"], [0, 0])
    assert not np.allclose(sky.data[[16, 46], [15, 45]], out["sky"])


@pytest.mark.parametrize("reactivate", [None, True])
def test_sequential_reactivation_after_sky_update(monkeypatch, reactivate):
    monkeypatch.setattr(allfit.groupfit_cpp, "supports_sequential_fit", lambda psf: False)
    offsets = iter([0.0, 5.0, 5.0, 5.0])
    monkeypatch.setattr(
        allfit._SequentialFitter, "_local_sky_offsets",
        lambda fitter, centers, radii: np.full(fitter.nstars, next(offsets)),
    )
    psf = models.PSFGaussian([1.2, 1.2, 0.0], npix=15)
    y, x = np.mgrid[:40, :40]
    image = CCDData(25.0 + psf(x, y, [100.0, 20.0, 20.0]),
                    error=np.ones_like(x, dtype=float))
    cat = Table({"amp": [100.0], "x": [20.0], "y": [20.0]})
    kwargs = {} if reactivate is None else dict(reactivate=reactivate)

    result, _, _ = allfit.fit(
        psf, image, cat, method="sequential", recenter=False,
        reskyiter=2, maxiter=6, **kwargs,
    )

    if reactivate:
        assert result["niter"][0] == 3
        assert result["amp"][0] < 95
    else:
        assert result["niter"][0] == 1
        assert result["amp"][0] == pytest.approx(100, abs=0.01)


def test_native_sequential_path_builds_pixel_lists_without_python_geometry(monkeypatch):
    psf = models.PSFGaussian([1.2, 1.2, 0.0], npix=15)
    if not allfit.groupfit_cpp.supports_sequential_fit(psf):
        pytest.skip("C++ sequential fit is unavailable")
    y, x = np.mgrid[:42, :46]
    truth = [(80., 10.3, 14.1), (51., 12.7, 14.8), (35., 0.8, 4.0)]
    data = 25.0 + sum(psf(x, y, star) for star in truth)
    image = CCDData(data, error=np.full_like(data, 1.0), mask=(x == 11) & (y == 14))
    cat = Table(rows=[(0.85 * amp, sx, sy) for amp, sx, sy in truth], names=("amp", "x", "y"))
    kwargs = dict(method="sequential", recenter=False, skyfit=False,
                  reactivate=True, reskyiter=0, minpercdiff=0.001)

    with monkeypatch.context() as patch:
        patch.setattr(allfit.groupfit_cpp, "supports_sequential_fit", lambda psf: False)
        reference, reference_model, reference_sky = allfit.fit(psf, image, cat, **kwargs)

    def unexpected_box(*args, **kwargs):
        pytest.fail("Native sequential fitting should build pixel lists in C++")

    monkeypatch.setattr(psf, "starbbox", unexpected_box)
    actual, model, sky = allfit.fit(psf, image, cat, **kwargs)
    for column in ("amp", "amp_error", "sky", "chisq", "rms"):
        np.testing.assert_allclose(actual[column], reference[column], atol=1e-6)
    np.testing.assert_allclose(model.data, reference_model.data, atol=1e-6)
    np.testing.assert_allclose(sky.data, reference_sky.data, atol=1e-6)


def test_adaptive_sky_pauses_and_resumes_after_model_change(monkeypatch):
    monkeypatch.setattr(allfit.groupfit_cpp, "supports_sequential_fit", lambda psf: False)
    psf = models.PSFGaussian([1.2, 1.2, 0.0], npix=15)
    y, x = np.mgrid[:40, :40]
    image = CCDData(25.0 + psf(x, y, [100.0, 20.0, 20.0]),
                    error=np.ones_like(x, dtype=float))
    cat = Table({"amp": [100.0], "x": [20.0], "y": [20.0]})

    def simulated_sweep(fitter, *args):
        if fitter.niter == 7:
            fitter.pars[0] += 10.0
        return 100.0

    monkeypatch.setattr(allfit._SequentialFitter, "_sweep_python", simulated_sweep)
    monkeypatch.setattr(allfit._SequentialFitter, "_sky_change", lambda *args: 0.0)
    fixed, _, _ = allfit.fit(
        psf, image, cat, method="sequential", nofreeze=True, maxiter=10, sky_tolerance=None,
    )
    adaptive, _, _ = allfit.fit(
        psf, image, cat, method="sequential", nofreeze=True, maxiter=10,
    )
    assert fixed.meta["sky_refresh_sweeps"] == [2, 4, 6, 8, 10]
    assert adaptive.meta["sky_refresh_sweeps"] == [2, 4, 8, 10]


@pytest.mark.parametrize("spatial,empirical,fine_core", [
    (False, False, False), (True, False, False), (False, True, False),
    (True, True, False), (False, False, True),
])
def test_native_sequential_bilinear_lookup(monkeypatch, spatial, empirical, fine_core):
    from prometheus import groupfit_cpp

    if not groupfit_cpp.sequential_bilinear_lookup:
        pytest.skip("C++ sequential lookup fitting is unavailable")
    psf = models.PSFGaussian([1.2, 1.45, 0.13], npix=15, binned=spatial)
    ytab, xtab = np.mgrid[-7:8, -7:8]
    correction = 0.14 * xtab * np.exp(-(xtab**2 + ytab**2) / 3.5)
    if empirical:
        correction += psf(xtab, ytab, [1., 0., 0.])
    data = np.stack((correction, correction / 10, -correction / 12,
                     correction / 15), axis=-1) if spatial else correction
    psf.lookup = models.PSFEmpirical(data, imshape=(36, 40), lookup=True, korder=3)
    assert not groupfit_cpp.supports_sequential_fit(psf)
    table = models.PSFEmpirical(data, imshape=(36, 40), lookup=not empirical)
    if empirical:
        psf = table
    else:
        psf.lookup = table
    if fine_core:
        if not groupfit_cpp.fine_core_lookup:
            pytest.skip("C++ fine-core lookup is unavailable")
        fy, fx = np.mgrid[-6:7, -6:7] * .5
        fine = .08 * (fy + fx) * np.exp(-(fx**2 + fy**2) / 4)
        psf.lookup = models.CoreLookup(data, fine, 1.5, 3.)
    assert groupfit_cpp.supports_sequential_fit(psf)

    y, x = np.mgrid[:36, :40]
    stars = np.array([[92., 14.27, 13.38], [65., 17.61, 14.12], [70., 28.64, 25.24]])
    image_data = 30. + sum(psf(x, y, star) for star in stars)
    image = CCDData(image_data, error=np.ones_like(image_data), mask=(x == 14) & (y == 14))
    cat = Table({"amp": stars[:, 0] * 0.85,
                 "x": stars[:, 1] + 0.23, "y": stars[:, 2] - 0.17})

    def run():
        return allfit.fit(psf, image, cat, method="sequential", fitradius=4,
                          maxiter=40, minpercdiff=0.001, reskyiter=0, nofreeze=True)

    def unexpected_python_sweep(*args, **kwargs):
        pytest.fail("A bilinear lookup must stay in the native sweep")

    with monkeypatch.context() as native:
        native.setattr(allfit._SequentialFitter, "_sweep_python", unexpected_python_sweep)
        result, model, _ = run()
    monkeypatch.setattr(groupfit_cpp, "sequential_bilinear_lookup", False)
    reference, reference_model, _ = run()
    for name, truth, atol in zip(("amp", "x", "y"), stars.T, (0.1, 0.002, 0.002)):
        np.testing.assert_allclose(result[name], truth, atol=atol)
        np.testing.assert_allclose(result[name], reference[name], atol=atol)
    if not empirical:
        for row in result:
            grid_y, grid_x = np.mgrid[-8:9, -8:9]
            grid_x = grid_x + int(np.round(row['x']))
            grid_y = grid_y + int(np.round(row['y']))
            pars = [1., row['x'], row['y']]
            with_lookup = psf(grid_x, grid_y, pars=pars)
            analytic = psf(grid_x, grid_y, pars=pars, nolookup=True)
            expected = psf.flux() + np.sum(with_lookup - analytic)
            np.testing.assert_allclose(row['flux'], expected * row['amp'], rtol=1e-12)
            np.testing.assert_allclose(row['flux_error'], expected * row['amp_error'], rtol=1e-12)
    assert np.all(np.isfinite(result["amp_error"]))
    np.testing.assert_allclose(model.data[~image.mask], reference_model.data[~image.mask], atol=0.1)


@pytest.mark.parametrize("family,params", [
    (models.PSFGaussian, [0.72, 0.92, 0.3]),
    (models.PSFMoffat, [1.1, 1.3, 0.3, 4.0]),
    (models.PSFPenny, [0.72, 0.92, 0.3, 0.1, 1.3]),
    (models.PSFPenny, [0.72, 0.92, 0.3, 0.05, 0.033]),
])
def test_native_sequential_sampled_binned_profile(monkeypatch, family, params):
    from prometheus import groupfit_cpp

    psf = family(params, npix=7, binned=True)
    if not groupfit_cpp.supports_sequential_fit(psf):
        pytest.skip("Native sequential fitting is unavailable")

    rng = np.random.default_rng(212)
    rows, cols = np.mgrid[:40, :40]
    origin_x, origin_y = 8 * cols.ravel() + 4, 8 * rows.ravel() + 4
    xc, yc = (origin_x + rng.uniform(-0.5, 0.5, origin_x.size),
              origin_y + rng.uniform(-0.5, 0.5, origin_y.size))
    amplitude = rng.uniform(80.0, 120.0, xc.size)
    data = np.full((320, 320), 30.0)
    dy, dx = np.mgrid[-3:4, -3:4]
    for bx, by, x, y, amp in zip(origin_x, origin_y, xc, yc, amplitude):
        px, py = bx + dx, by + dy
        data[py, px] += psf(px, py, [amp, x, y])
    image = CCDData(data, error=np.ones_like(data))
    seed = Table(dict(x=xc + 0.23, y=yc - 0.19, amp=0.88 * amplitude))

    def run():
        return allfit.fit(
            psf, image, seed, method="sequential", fitradius=2, maxiter=12,
            minpercdiff=0.001, reskyiter=0, skyfit=False,
        )

    result, model, _ = run()
    native = groupfit_cpp.sequential_fit

    def direct_integration(*args):
        # Extending one bound disables tabulation. The isolated star's
        # solution is well inside both the original and extended bounds.
        args = list(args)
        args[7] = args[7].copy()
        args[7][1] += 20
        return native(*args)

    monkeypatch.setattr(groupfit_cpp, "sequential_fit", direct_integration)
    reference, exact_model, _ = run()
    np.testing.assert_allclose(result["amp"], reference["amp"], rtol=2e-5)
    np.testing.assert_allclose(result["x"], reference["x"], atol=3e-5, rtol=0)
    np.testing.assert_allclose(result["y"], reference["y"], atol=3e-5, rtol=0)
    np.testing.assert_allclose(result["amp_error"], reference["amp_error"], rtol=2e-4)
    np.testing.assert_allclose(model.data, exact_model.data, atol=0.002)
