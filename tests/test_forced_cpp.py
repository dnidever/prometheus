import numpy as np
import pytest
from astropy.table import Table

from prometheus import forced, groupfit_cpp, models
from prometheus.ccddata import CCDData


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("binned", [False, True])
@pytest.mark.parametrize("recenter", [False, True])
@pytest.mark.parametrize("fine_core", [False, True])
def test_forced_native_matches_python(monkeypatch, dtype, binned, recenter, fine_core):
    prefix = "forced_recenter" if recenter else "forced_amplitudes"
    kernel_name = prefix + ("_f32" if dtype == np.float32 else "_f64")
    kernel = getattr(forced, kernel_name)
    if kernel is None:
        pytest.skip("C++ forced photometry is unavailable")
    psf = models.PSFGaussian([1.2, 1.4, 0.2], npix=15, binned=binned)
    if fine_core:
        if not groupfit_cpp.fine_core_lookup:
            pytest.skip("C++ fine-core lookup is unavailable")
        fy, fx = np.mgrid[-6:7, -6:7] * .5
        fine = .07 * (fx - fy) * np.exp(-(fx**2 + fy**2) / 4)
        psf.lookup = models.CoreLookup(np.zeros((15, 15)), fine, 1.5, 3.)
    y, x = np.mgrid[:28, :28]
    data = 0.2 * np.sin(x + y)
    cat = Table({
        "x": [2.2, 5.1, 6.1, 23.9], "y": [4.1, 5.4, 7.3, 25.9],
        "amp": [61., 0., 22., 37.], "sky": np.zeros(4),
        "converged": [False, False, True, False],
        "amp_error": np.full(4, -1.), "dx": np.full(4, 2.),
        "dy": np.full(4, 3.), "chisq": np.full(4, -2.), "npix": np.full(4, -3),
        "cov_xx": np.full(4, np.nan), "cov_xy": np.full(4, np.nan),
        "cov_yy": np.full(4, np.nan),
    })
    for star, truth in zip(cat, [85., 60., 22., 49.]):
        data += psf(x, y, [truth, star["x"] + 0.17 * recenter, star["y"] - 0.13 * recenter])
        data -= psf(x, y, [star["amp"], star["x"], star["y"]])
    error = 0.8 + 0.1 * (x % 11)
    native_image = CCDData(data.astype(dtype), error=error)
    reference_image = CCDData(data.astype(dtype), error=error)
    _ = native_image.sky, reference_image.sky
    calls = []

    def checked_kernel(*args):
        result = kernel(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(forced, kernel_name, checked_kernel)
    actual, updated = forced.solve(psf, native_image, cat, fitradius=3.3, recenter=recenter)
    assert calls == [True]
    assert updated is native_image

    monkeypatch.setattr(forced, kernel_name, None)
    expected, _ = forced.solve(psf, reference_image, cat, fitradius=3.3, recenter=recenter)
    tol = 1e-5 if dtype == np.float32 else 1e-11
    for column in ("amp", "amp_error", "dx", "dy", "chisq", "npix"):
        np.testing.assert_allclose(actual[column], expected[column], rtol=tol, atol=tol)
        assert actual[column][2] == cat[column][2]
    np.testing.assert_allclose(updated.data, reference_image.data, atol=tol)
    if recenter:
        for column in ("cov_xx", "cov_xy", "cov_yy"):
            np.testing.assert_allclose(actual[column], expected[column], rtol=tol, atol=tol)
        assert np.all(actual["cov_xx"][~cat["converged"]] > 0)
        assert np.any(np.abs(actual["dx"][~cat["converged"]]) > 0.05)
        np.testing.assert_array_equal(actual["x"], cat["x"])
        np.testing.assert_array_equal(actual["y"], cat["y"])


def test_fixed_forced_zero_amplitude_reports_finite_uncertainty():
    psf = models.PSFGaussian(npix=13)
    data = np.full((18, 18), -2.)
    image = CCDData(data, error=np.ones_like(data))
    cat = Table({"amp": [0.], "x": [8.3], "y": [8.1]})
    amp, amp_error, *_ = forced.solveone(psf, image, cat, recenter=False)
    assert amp == 0
    assert np.isfinite(amp_error) and amp_error > 0


def test_native_forced_relocation_restores_models_leaving_exposure():
    if not forced.forced_bilinear_lookup:
        pytest.skip("C++ forced relocation is unavailable")
    psf = models.PSFGaussian([1.2, 1.35, 0.2], npix=15)
    yy, xx = np.mgrid[-7:8, -7:8]
    psf.lookup = models.PSFEmpirical(0.08 * xx * np.exp(-(xx**2 + yy**2) / 5), lookup=True)
    old = Table({"x": [2.1, 5., 10.], "y": [4., 4.2, 7.8], "amp": [60., 55., 37.],
                 "sky": np.zeros(3), "converged": np.zeros(3, dtype=bool),
                 "dx": np.zeros(3), "dy": np.zeros(3), "amp_error": np.zeros(3),
                 "chisq": np.zeros(3), "npix": np.zeros(3, dtype=int)})
    moved = old.copy()
    moved["x"] = [-0.2, 5.3, 10.05]
    moved["y"] = [4., 4.4, 7.9]
    pixels = np.zeros((20, 20))
    psf.add(pixels, moved[1:], nocopy=True)
    psf.sub(pixels, old, nocopy=True)
    residual = CCDData(pixels, error=np.ones_like(pixels))
    _ = residual.sky
    positions = np.column_stack((old["x"], old["y"]))
    out, residual = forced._solve_native(psf, residual, moved, 3, False, positions)
    np.testing.assert_allclose(out["amp"], [0., 55., 37.], atol=1e-11)
    np.testing.assert_allclose(residual.data, 0., atol=1e-11)
    assert out["npix"][0] == 0


@pytest.mark.parametrize("recenter", [False, True])
def test_forced_native_skips_off_image_star(monkeypatch, recenter):
    """A star off the image no longer sends the whole exposure to Python."""
    kernel_name = ("forced_recenter" if recenter else "forced_amplitudes") + "_f64"
    kernel = getattr(forced, kernel_name)
    if kernel is None:
        pytest.skip("C++ forced photometry is unavailable")
    psf = models.PSFGaussian([1.2, 1.4, 0.2], npix=15)
    y, x = np.mgrid[:28, :28]
    cat = Table({
        "x": [8.2, 17.1, 40.0], "y": [9.1, 15.4, 12.0],
        "amp": [0., 0., 0.], "sky": np.zeros(3), "converged": [False, False, False],
        "amp_error": np.zeros(3), "dx": np.zeros(3), "dy": np.zeros(3),
        "chisq": np.zeros(3), "npix": np.zeros(3, int),
        "cov_xx": np.full(3, np.nan), "cov_xy": np.full(3, np.nan), "cov_yy": np.full(3, np.nan),
    })
    data = sum(psf(x, y, [a, s["x"], s["y"]]) for s, a in zip(cat[:2], (80., 45.)))
    error = np.full(data.shape, 0.5)
    native_image = CCDData(data.copy(), error=error)
    reference_image = CCDData(data.copy(), error=error)
    _ = native_image.sky, reference_image.sky
    calls = []

    def checked_kernel(*args):
        result = kernel(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(forced, kernel_name, checked_kernel)
    actual, _ = forced.solve(psf, native_image, cat, fitradius=3.3, recenter=recenter)
    assert calls == [True]
    monkeypatch.setattr(forced, kernel_name, None)
    expected, _ = forced.solve(psf, reference_image, cat[:2], fitradius=3.3, recenter=recenter)
    np.testing.assert_allclose(actual["amp"][:2], expected["amp"], rtol=1e-9)
    assert actual["amp"][2] == 0 and actual["npix"][2] == 0

