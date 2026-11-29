import numpy as np
import pytest

from prometheus import models
from prometheus import models_cpp


pytestmark = pytest.mark.skipif(
    not models_cpp.available(), reason="C++ model extension is not built"
)


@pytest.fixture
def gaussian_case():
    y, x = np.mgrid[7:14, 11:19]
    pars = np.array([135.0, 14.2, 9.7, 1.45, 2.1, 0.37])
    return x.astype(float), y.astype(float), pars


def test_gaussian_values_match_python(gaussian_case):
    x, y, pars = gaussian_case
    expected = models.gaussian2d(x, y, pars)
    actual = models_cpp.gaussian2d(x, y, pars)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


def test_gaussian_derivatives_match_python(gaussian_case):
    x, y, pars = gaussian_case
    expected_model, expected_derivatives = models.gaussian2d(
        x, y, pars, deriv=True
    )
    actual_model, actual_derivatives = models_cpp.gaussian2d(
        x, y, pars, deriv=True
    )
    np.testing.assert_allclose(actual_model, expected_model, rtol=2e-13)
    for actual, expected in zip(actual_derivatives, expected_derivatives):
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


def test_gaussian_pixel_integration_matches_python(gaussian_case):
    x, y, pars = gaussian_case
    expected_model, expected_derivatives = models.gaussian2d_integrate(
        x, y, pars, deriv=True, osamp=4
    )
    actual_model, actual_derivatives = models_cpp.gaussian2d(
        x, y, pars, deriv=True, osamp=4
    )
    np.testing.assert_allclose(actual_model, expected_model, rtol=2e-13)
    for actual, expected in zip(actual_derivatives[:3], expected_derivatives[:3]):
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


def test_gaussian_flux_and_fwhm_match_python(gaussian_case):
    _, _, pars = gaussian_case
    assert models_cpp.gaussian2d_flux(pars) == pytest.approx(
        models.gaussian2d_flux(pars), rel=2e-15
    )
    assert models_cpp.gaussian2d_fwhm(pars) == pytest.approx(
        models.gaussian2d_fwhm(pars), rel=2e-15
    )


@pytest.fixture
def moffat_case():
    y, x = np.mgrid[7:14, 11:19]
    pars = np.array([135.0, 14.2, 9.7, 2.45, 2.1, 0.37, 2.5])
    return x.astype(float), y.astype(float), pars


def subpixel_average(function, x, y, pars, osamp):
    result = np.zeros_like(x, dtype=float)
    offsets = (np.arange(osamp, dtype=float) + 0.5) / osamp - 0.5
    for dy in offsets:
        for dx in offsets:
            result += function(x + dx, y + dy, pars)
    return result / osamp**2


def finite_difference(function, x, y, pars, index, relative_step=2e-6):
    step = relative_step * max(abs(pars[index]), 1.0)
    upper = pars.copy()
    lower = pars.copy()
    upper[index] += step
    lower[index] -= step
    return (function(x, y, upper) - function(x, y, lower)) / (2 * step)


def sersic_reference(x, y, pars):
    amp, x0, y0, kserc, alpha, axis_ratio, theta = pars
    u = x - x0
    v = y - y0
    cost2 = np.cos(theta) ** 2
    sint2 = np.sin(theta) ** 2
    sin2t = np.sin(2.0 * theta)
    ratio2 = axis_ratio**2
    a = cost2 + sint2 / ratio2
    b = sin2t - sin2t / ratio2
    c = sint2 + cost2 / ratio2
    radius = np.sqrt(a * u**2 + b * u * v + c * v**2)
    return amp * np.exp(-kserc * radius**alpha)


@pytest.mark.parametrize("osamp", [1, 2, 4])
def test_moffat_values_and_derivatives_match_python(moffat_case, osamp):
    x, y, pars = moffat_case
    reference = lambda xx, yy, pp: subpixel_average(
        models.moffat2d, xx, yy, pp, osamp
    )
    expected_model = reference(x, y, pars)
    expected_derivatives = [
        finite_difference(reference, x, y, pars, index)
        for index in range(len(pars))
    ]
    actual_model, actual_derivatives = models_cpp.moffat2d(
        x, y, pars, deriv=True, osamp=osamp
    )
    np.testing.assert_allclose(actual_model, expected_model, rtol=2e-13)
    for actual, expected in zip(actual_derivatives, expected_derivatives):
        np.testing.assert_allclose(
            actual, expected, rtol=2e-5, atol=2e-7
        )


def test_moffat_flux_and_fwhm_match_python(moffat_case):
    _, _, pars = moffat_case
    assert models_cpp.moffat2d_flux(pars) == pytest.approx(
        models.moffat2d_flux(pars), rel=2e-15
    )
    assert models_cpp.moffat2d_fwhm(pars) == pytest.approx(
        models.moffat2d_fwhm(pars), rel=2e-15
    )


@pytest.mark.parametrize(
    "pars",
    [
        [1, 0, 0, 0, 1, 0, 2.5],
        [1, 0, 0, 1, -1, 0, 2.5],
        [1, 0, 0, 1, 1, 0, 1.0],
    ],
)
def test_moffat_rejects_invalid_shape_parameters(pars):
    with pytest.raises(ValueError):
        models_cpp.moffat2d([0.0], [0.0], pars)


@pytest.fixture
def penny_case():
    y, x = np.mgrid[7:14, 11:19]
    pars = np.array([135.0, 14.2, 9.7, 1.45, 2.1, 0.37, 0.18, 5.3])
    return x.astype(float), y.astype(float), pars


@pytest.mark.parametrize("osamp", [1, 2, 4])
def test_penny_values_and_derivatives_match_python(penny_case, osamp):
    x, y, pars = penny_case
    reference = lambda xx, yy, pp: subpixel_average(
        models.penny2d, xx, yy, pp, osamp
    )
    expected_model = reference(x, y, pars)
    expected_derivatives = [
        finite_difference(reference, x, y, pars, index)
        for index in range(len(pars))
    ]
    actual_model, actual_derivatives = models_cpp.penny2d(
        x, y, pars, deriv=True, osamp=osamp
    )
    np.testing.assert_allclose(actual_model, expected_model, rtol=3e-13)
    for actual, expected in zip(actual_derivatives, expected_derivatives):
        np.testing.assert_allclose(
            actual, expected, rtol=3e-5, atol=3e-7
        )


def test_penny_flux_matches_python(penny_case):
    _, _, pars = penny_case
    assert models_cpp.penny2d_flux(pars) == pytest.approx(
        models.penny2d_flux(pars), rel=2e-15
    )


@pytest.mark.parametrize(
    "pars",
    [
        [1, 0, 0, 0, 1, 0, 0.2, 5],
        [1, 0, 0, 1, 1, 0, -0.1, 5],
        [1, 0, 0, 1, 1, 0, 1.1, 5],
        [1, 0, 0, 1, 1, 0, 0.2, 0],
    ],
)
def test_penny_rejects_invalid_shape_parameters(pars):
    with pytest.raises(ValueError):
        models_cpp.penny2d([0.0], [0.0], pars)


@pytest.fixture
def gausspow_case():
    y, x = np.mgrid[7:14, 11:19]
    pars = np.array([135.0, 14.2, 9.7, 1.45, 2.1, 0.37, 0.9, 0.8])
    return x.astype(float), y.astype(float), pars


@pytest.mark.parametrize("osamp", [1, 2, 4])
def test_gausspow_values_and_derivatives_match_python(gausspow_case, osamp):
    x, y, pars = gausspow_case
    reference = lambda xx, yy, pp: subpixel_average(
        models.gausspow2d, xx, yy, pp, osamp
    )
    expected_model = reference(x, y, pars)
    expected_derivatives = [
        finite_difference(reference, x, y, pars, index)
        for index in range(len(pars))
    ]
    actual_model, actual_derivatives = models_cpp.gausspow2d(
        x, y, pars, deriv=True, osamp=osamp
    )
    np.testing.assert_allclose(actual_model, expected_model, rtol=3e-13)
    for actual, expected in zip(actual_derivatives, expected_derivatives):
        np.testing.assert_allclose(
            actual, expected, rtol=4e-5, atol=3e-7
        )


def test_gausspow_flux_matches_python(gausspow_case):
    _, _, pars = gausspow_case
    assert models_cpp.gausspow2d_flux(pars) == pytest.approx(
        models.gausspow2d_flux(pars), rel=2e-15
    )


@pytest.fixture
def sersic_case():
    y, x = np.mgrid[7:14, 11:19]
    pars = np.array([135.0, 14.2, 9.7, 0.72, 0.83, 0.67, 0.37])
    return x.astype(float), y.astype(float), pars


@pytest.mark.parametrize("osamp", [1, 2, 4])
def test_sersic_values_and_derivatives(sersic_case, osamp):
    x, y, pars = sersic_case
    reference = lambda xx, yy, pp: subpixel_average(
        sersic_reference, xx, yy, pp, osamp
    )
    expected_model = reference(x, y, pars)
    expected_derivatives = [
        finite_difference(reference, x, y, pars, index)
        for index in range(len(pars))
    ]
    actual_model, actual_derivatives = models_cpp.sersic2d(
        x, y, pars, deriv=True, osamp=osamp
    )
    np.testing.assert_allclose(actual_model, expected_model, rtol=3e-13)
    for actual, expected in zip(actual_derivatives, expected_derivatives):
        np.testing.assert_allclose(
            actual, expected, rtol=5e-5, atol=5e-7
        )


def test_sersic_center_derivatives_are_finite():
    pars = np.array([10.0, 3.0, 4.0, 0.8, 0.5, 0.7, 0.2])
    model, derivatives = models_cpp.sersic2d(
        [3.0], [4.0], pars, deriv=True
    )
    assert model[0] == pytest.approx(10.0)
    assert np.all(np.isfinite(np.asarray(derivatives)))
    np.testing.assert_allclose(np.asarray(derivatives)[1:, 0], 0.0)


def test_sersic_flux_matches_direct_formula(sersic_case):
    _, _, pars = sersic_case
    expected = (
        2
        * np.pi
        * pars[5]
        * pars[0]
        * pytest.importorskip("scipy.special").gamma(2 / pars[4])
        / (pars[4] * pars[3] ** (2 / pars[4]))
    )
    assert models_cpp.sersic2d_flux(pars) == pytest.approx(expected, rel=2e-14)
    assert models_cpp.sersic2d_fwhm(pars) > 0


@pytest.mark.parametrize(
    "pars",
    [
        [1, 0, 0, 0, 1, 0.8, 0],
        [1, 0, 0, 1, 0, 0.8, 0],
        [1, 0, 0, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 1.1, 0],
        [1, 0, 0, 1, 1, 0.8, np.nan],
    ],
)
def test_sersic_rejects_invalid_parameters(pars):
    with pytest.raises(ValueError):
        models_cpp.sersic2d([0.0], [0.0], pars)


def test_ellipse_coefficient_round_trip():
    source = np.array([1.7, 2.4, 0.31])
    coefficients = models_cpp.gaussian2d_sigtheta2abc(*source)
    recovered = models_cpp.gaussian2d_abc2sigtheta(*coefficients)
    np.testing.assert_allclose(recovered, source, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize(
    ("name", "pars"),
    [
        ("gaussian", [10, 0.2, -0.1, 1.2, 1.5, 0.2]),
        ("moffat", [10, 0.2, -0.1, 1.2, 1.5, 0.2, 2.5]),
        ("penny", [10, 0.2, -0.1, 1.2, 1.5, 0.2, 0.1, 4]),
        ("gausspow", [10, 0.2, -0.1, 1.2, 1.5, 0.2, 1, 1]),
        ("sersic", [10, 0.2, -0.1, 0.8, 1.0, 0.7, 0.2]),
    ],
)
def test_native_dispatcher(name, pars):
    direct = getattr(models_cpp, f"{name}2d")(
        [0.0, 1.0], [0.0, 1.0], pars
    )
    dispatched = models_cpp.model2d(
        name, [0.0, 1.0], [0.0, 1.0], pars
    )
    np.testing.assert_allclose(dispatched, direct)
    assert np.isfinite(models_cpp.model2d_flux(name, pars))
    assert np.isfinite(models_cpp.model2d_fwhm(name, pars))


def test_public_models_api_uses_native_backend(sersic_case):
    x, y, pars = sersic_case
    assert models.native_available
    np.testing.assert_allclose(
        models.sersic2d(x, y, pars),
        models_cpp.sersic2d(x, y, pars),
    )
    np.testing.assert_allclose(
        models.sersic2d_integrate(x, y, pars, osamp=3),
        models_cpp.sersic2d(x, y, pars, osamp=3),
    )


@pytest.mark.parametrize(
    ("psf", "stellar"),
    [
        (models.PSFGaussian([1.2, 1.5, 0.2]), [10.0, 3.2, 3.1]),
        (models.PSFMoffat([1.2, 1.5, 0.2, 2.5]), [10.0, 3.2, 3.1]),
        (models.PSFPenny([1.2, 1.5, 0.2, 0.1, 4]), [10.0, 3.2, 3.1]),
        (models.PSFGausspow([1.2, 1.5, 0.2, 1, 1]), [10.0, 3.2, 3.1]),
        (models.Sersic([0.8, 1.0, 0.7, 0.2]), [10.0, 3.2, 3.1]),
    ],
)
def test_existing_psf_classes_evaluate_native_models(psf, stellar):
    y, x = np.mgrid[0:7, 0:7]
    model, derivatives = psf.evaluate(
        x, y, np.hstack((stellar, psf.params)), deriv=True
    )
    assert model.shape == x.shape
    assert len(derivatives) == 3 + len(psf.params)
    assert np.all(np.isfinite(model))
    assert np.all(np.isfinite(np.asarray(derivatives)))


def test_empirical_bilinear_values_and_derivatives():
    yy, xx = np.mgrid[-3:4, -3:4]
    data = np.exp(-0.5 * (xx**2 + yy**2) / 1.3**2)
    x = np.array([9.7, 10.2, 10.95])
    y = np.array([12.1, 11.8, 10.95])
    pars = np.array([120.0, 10.1, 11.9])
    model, derivatives = models_cpp.empirical2d(
        x, y, pars, data, deriv=True
    )
    expected_derivatives = [
        finite_difference(
            lambda xxv, yyv, pp: models_cpp.empirical2d(
                xxv, yyv, pp, data
            ),
            x,
            y,
            pars,
            index,
            relative_step=1e-5,
        )
        for index in range(3)
    ]
    assert np.all(np.isfinite(model))
    for actual, expected in zip(derivatives, expected_derivatives):
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)


def test_spatially_varying_empirical_model():
    yy, xx = np.mgrid[-2:3, -2:3]
    data = np.zeros((5, 5, 4))
    data[:, :, 0] = np.exp(-0.5 * (xx**2 + yy**2))
    data[:, :, 1] = 0.1 * data[:, :, 0]
    data[:, :, 2] = -0.2 * data[:, :, 0]
    data[:, :, 3] = 0.05 * data[:, :, 0]
    value = models_cpp.empirical2d(
        [20.0], [30.0], [2.0, 20.0, 30.0], data, (100, 200)
    )
    relx = (20 - 100) / 200 * 2
    rely = (30 - 50) / 100 * 2
    expected = 2.0 * (
        data[2, 2, 0]
        + relx * data[2, 2, 1]
        + rely * data[2, 2, 2]
        + relx * rely * data[2, 2, 3]
    )
    assert value[0] == pytest.approx(expected)


@pytest.mark.parametrize("psf_type", range(1, 6))
def test_model_metadata_helpers(psf_type):
    estimates = models_cpp.model2d_estimates(psf_type, 100.0, 5.2, 6.1)
    bounds = models_cpp.model2d_bounds(psf_type)
    maxsteps = models_cpp.model2d_maxsteps(psf_type, estimates)
    assert estimates.shape == maxsteps.shape
    assert bounds.shape == (len(estimates), 2)
    assert np.all(estimates >= bounds[:, 0])
    assert np.all(estimates <= bounds[:, 1])
    np.testing.assert_allclose(
        models_cpp.model2d(psf_type, [5.2], [6.1], estimates),
        getattr(
            models_cpp,
            f"{('gaussian', 'moffat', 'penny', 'gausspow', 'sersic')[psf_type - 1]}2d",
        )([5.2], [6.1], estimates),
    )
