"""Python-facing adapters for the optional native model kernels.

The public functions in :mod:`prometheus.models` retain their existing API.
This module provides the lower-level, contiguous-array interface that will
also be used by the native group-fitting engine.
"""

from __future__ import annotations

import numpy as np

try:
    from . import _models_cpp
except ImportError as exc:  # pragma: no cover - exercised only without a build
    _models_cpp = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def available() -> bool:
    """Return whether the native extension is available."""

    return _models_cpp is not None


def _require_extension():
    if _models_cpp is None:
        raise ImportError(
            "The Prometheus C++ model extension has not been built"
        ) from _IMPORT_ERROR
    return _models_cpp


def gaussian2d(x, y, pars, deriv=False, nderiv=None, osamp=1):
    """Evaluate the native Gaussian with the ``models.gaussian2d`` API."""

    extension = _require_extension()
    x_array, y_array = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    )
    shape = x_array.shape
    derivative_count = 0 if not deriv else (6 if nderiv is None or nderiv <= 0 else nderiv)
    model, jacobian = extension.gaussian2d(
        np.ascontiguousarray(x_array.ravel()),
        np.ascontiguousarray(y_array.ravel()),
        np.ascontiguousarray(pars, dtype=np.float64),
        derivative_count,
        osamp,
    )
    model = np.asarray(model).reshape(shape)
    if not deriv:
        return model
    derivatives = [
        np.asarray(jacobian[:, index]).reshape(shape)
        for index in range(derivative_count)
    ]
    return model, derivatives


def gaussian2d_flux(pars):
    """Return the integrated flux of a native Gaussian model."""

    return _require_extension().gaussian2d_flux(
        np.ascontiguousarray(pars, dtype=np.float64)
    )


def gaussian2d_fwhm(pars):
    """Return the representative FWHM of a native Gaussian model."""

    return _require_extension().gaussian2d_fwhm(
        np.ascontiguousarray(pars, dtype=np.float64)
    )


def _evaluate_model(name, x, y, pars, deriv, nderiv, osamp, max_derivatives):
    extension = _require_extension()
    x_array, y_array = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    )
    shape = x_array.shape
    derivative_count = (
        0
        if not deriv
        else (
            max_derivatives
            if nderiv is None or nderiv <= 0
            else nderiv
        )
    )
    model, jacobian = getattr(extension, name)(
        np.ascontiguousarray(x_array.ravel()),
        np.ascontiguousarray(y_array.ravel()),
        np.ascontiguousarray(pars, dtype=np.float64),
        derivative_count,
        osamp,
    )
    model = np.asarray(model).reshape(shape)
    if not deriv:
        return model
    return model, [
        np.asarray(jacobian[:, index]).reshape(shape)
        for index in range(derivative_count)
    ]


def moffat2d(x, y, pars, deriv=False, nderiv=None, osamp=1):
    """Evaluate the native Moffat model and optional derivatives."""

    return _evaluate_model(
        "moffat2d", x, y, pars, deriv, nderiv, osamp, 7
    )


def moffat2d_flux(pars):
    """Return the integrated flux of a native Moffat model."""

    return _require_extension().moffat2d_flux(
        np.ascontiguousarray(pars, dtype=np.float64)
    )


def moffat2d_fwhm(pars):
    """Return the representative FWHM of a native Moffat model."""

    return _require_extension().moffat2d_fwhm(
        np.ascontiguousarray(pars, dtype=np.float64)
    )


def penny2d(x, y, pars, deriv=False, nderiv=None, osamp=1):
    """Evaluate the native Penny model and optional derivatives."""

    return _evaluate_model(
        "penny2d", x, y, pars, deriv, nderiv, osamp, 8
    )


def penny2d_flux(pars):
    """Return the integrated flux of a native Penny model."""

    return _require_extension().penny2d_flux(
        np.ascontiguousarray(pars, dtype=np.float64)
    )


def penny2d_fwhm(pars):
    """Return the representative FWHM of a native Penny model."""

    return _require_extension().penny2d_fwhm(
        np.ascontiguousarray(pars, dtype=np.float64)
    )


def gausspow2d(x, y, pars, deriv=False, nderiv=None, osamp=1):
    """Evaluate the native DoPHOT Gauss-power model."""

    return _evaluate_model(
        "gausspow2d", x, y, pars, deriv, nderiv, osamp, 8
    )


def gausspow2d_flux(pars):
    """Return the approximate integrated Gauss-power flux."""

    return _require_extension().gausspow2d_flux(
        np.ascontiguousarray(pars, dtype=np.float64)
    )


def gausspow2d_fwhm(pars):
    """Return the representative FWHM of a native Gauss-power model."""

    return _require_extension().gausspow2d_fwhm(
        np.ascontiguousarray(pars, dtype=np.float64)
    )


def sersic2d(x, y, pars, deriv=False, nderiv=None, osamp=1):
    """Evaluate the native elliptical Sérsic model."""

    return _evaluate_model(
        "sersic2d", x, y, pars, deriv, nderiv, osamp, 7
    )


def sersic2d_flux(pars):
    """Return the analytically integrated Sérsic flux."""

    return _require_extension().sersic2d_flux(
        np.ascontiguousarray(pars, dtype=np.float64)
    )


def sersic2d_fwhm(pars):
    """Return the representative FWHM of a native Sérsic model."""

    return _require_extension().sersic2d_fwhm(
        np.ascontiguousarray(pars, dtype=np.float64)
    )


def gaussian2d_sigtheta2abc(xsigma, ysigma, theta):
    """Convert ellipse sigmas and angle to quadratic coefficients."""

    return _require_extension().gaussian2d_sigtheta2abc(
        float(xsigma), float(ysigma), float(theta)
    )


def gaussian2d_abc2sigtheta(a, b, c):
    """Convert quadratic ellipse coefficients to sigmas and angle."""

    return _require_extension().gaussian2d_abc2sigtheta(
        float(a), float(b), float(c)
    )


_MODEL_INFO = {
    "gaussian": (gaussian2d, gaussian2d_flux, gaussian2d_fwhm),
    "moffat": (moffat2d, moffat2d_flux, moffat2d_fwhm),
    "penny": (penny2d, penny2d_flux, penny2d_fwhm),
    "gausspow": (gausspow2d, gausspow2d_flux, gausspow2d_fwhm),
    "sersic": (sersic2d, sersic2d_flux, sersic2d_fwhm),
}
_MODEL_TYPES = {
    "gaussian": 1,
    "moffat": 2,
    "penny": 3,
    "gausspow": 4,
    "sersic": 5,
}
_TYPE_NAMES = {value: key for key, value in _MODEL_TYPES.items()}


def model2d(name, x, y, pars, deriv=False, nderiv=None, osamp=1):
    """Evaluate any native analytic model by its public name."""

    key = _TYPE_NAMES.get(name, str(name).lower())
    if key not in _MODEL_TYPES:
        raise ValueError(
            f"Unsupported native model {name!r}; select "
            + ", ".join(_MODEL_INFO)
        )
    x_array, y_array = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    )
    shape = x_array.shape
    max_derivatives = (6, 7, 8, 8, 7)[_MODEL_TYPES[key] - 1]
    derivative_count = (
        0
        if not deriv
        else max_derivatives if nderiv is None or nderiv <= 0 else nderiv
    )
    model, jacobian = _require_extension().model2d(
        np.ascontiguousarray(x_array.ravel()),
        np.ascontiguousarray(y_array.ravel()),
        _MODEL_TYPES[key],
        np.ascontiguousarray(pars, dtype=np.float64),
        derivative_count,
        osamp,
    )
    model = np.asarray(model).reshape(shape)
    if not deriv:
        return model
    return model, [
        np.asarray(jacobian[:, index]).reshape(shape)
        for index in range(derivative_count)
    ]


def model2d_flux(name, pars):
    """Return the integrated flux for a named native model."""

    key = _TYPE_NAMES.get(name, str(name).lower())
    if key not in _MODEL_INFO:
        raise ValueError(f"Unsupported native model {name!r}")
    return _MODEL_INFO[key][1](pars)


def model2d_fwhm(name, pars):
    """Return the representative FWHM for a named native model."""

    key = _TYPE_NAMES.get(name, str(name).lower())
    if key not in _MODEL_INFO:
        raise ValueError(f"Unsupported native model {name!r}")
    return _MODEL_INFO[key][2](pars)


def empirical2d(
    x, y, pars, data, image_shape=None, deriv=False, nderiv=None
):
    """Evaluate a native bilinearly interpolated empirical PSF."""

    x_array, y_array = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    )
    shape = x_array.shape
    data_array = np.asarray(data, dtype=np.float64)
    if data_array.ndim == 2:
        native_data = data_array
    elif data_array.ndim == 3:
        native_data = data_array
    else:
        raise ValueError("data must be a two- or three-dimensional array")
    if image_shape is None:
        image_shape = (0, 0)
    derivative_count = (
        0 if not deriv else 3 if nderiv is None or nderiv <= 0 else nderiv
    )
    model, jacobian = _require_extension().empirical2d(
        np.ascontiguousarray(x_array.ravel()),
        np.ascontiguousarray(y_array.ravel()),
        np.ascontiguousarray(pars, dtype=np.float64),
        np.ascontiguousarray(native_data),
        np.ascontiguousarray(image_shape, dtype=np.int64),
        derivative_count,
    )
    model = np.asarray(model).reshape(shape)
    if not deriv:
        return model
    return model, [
        np.asarray(jacobian[:, index]).reshape(shape)
        for index in range(derivative_count)
    ]


def model2d_estimates(model, amplitude, x0, y0):
    """Return the Cython-compatible initial parameter estimates."""

    psf_type = _MODEL_TYPES.get(str(model).lower(), model)
    defaults = {
        1: [3.5, 3.0, 0.2],
        2: [3.5, 3.0, 0.2, 2.5],
        3: [3.5, 3.0, 0.2, 0.1, 5.0],
        4: [3.5, 3.0, 0.2, 4.0, 6.0],
        5: [0.3, 0.7, 0.2, 0.2],
    }
    if psf_type not in defaults:
        raise ValueError("model must identify an analytic PSF type from 1 to 5")
    return np.array([amplitude, x0, y0, *defaults[psf_type]], dtype=float)


def model2d_bounds(model):
    """Return Cython-compatible ``(npars, 2)`` fitting bounds."""

    psf_type = _MODEL_TYPES.get(str(model).lower(), model)
    bounds = {
        1: ([0, 0, 0, 0.1, 0.1, -np.pi],
            [1e30, 1e4, 1e4, 50, 50, np.pi]),
        2: ([0, 0, 0, 0.1, 0.1, -np.pi, 0.1],
            [1e30, 1e4, 1e4, 50, 50, np.pi, 10]),
        3: ([0, 0, 0, 0.1, 0.1, -np.pi, 0, 0.1],
            [1e30, 1e4, 1e4, 50, 50, np.pi, 1, 50]),
        4: ([0, 0, 0, 0.1, 0.1, -np.pi, 0.1, 0.1],
            [1e30, 1e4, 1e4, 50, 50, np.pi, 50, 50]),
        5: ([0, 0, 0, 0.01, 0.02, 0, -np.pi],
            [1e30, 1e4, 1e4, 20, 100, 1, np.pi]),
    }
    if psf_type not in bounds:
        raise ValueError("model must identify an analytic PSF type from 1 to 5")
    return np.asarray(bounds[psf_type], dtype=float).T


def model2d_maxsteps(model, pars):
    """Return Cython-compatible maximum nonlinear-fit steps."""

    psf_type = _MODEL_TYPES.get(str(model).lower(), model)
    fixed = {
        1: [0.5, 0.5, 0.5, 0.5, 0.05],
        2: [0.5, 0.5, 0.5, 0.5, 0.05, 0.03],
        3: [0.5, 0.5, 0.5, 0.5, 0.05, 0.01, 0.5],
        4: [0.5, 0.5, 0.5, 0.5, 0.05, 0.5, 0.5],
        5: [0.5, 0.5, 0.05, 0.1, 0.05, 0.05],
    }
    if psf_type not in fixed:
        raise ValueError("model must identify an analytic PSF type from 1 to 5")
    parameters = np.asarray(pars, dtype=float)
    return np.array([0.5 * parameters[0], *fixed[psf_type]], dtype=float)
