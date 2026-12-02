"""Adapter for native analytic group models and Jacobians."""

from functools import lru_cache

import numpy as np

from . import models

try:
    from ._models_cpp import group_model_jacobian, line_search_costs
except ImportError:
    group_model_jacobian = None
    line_search_costs = None


try:
    from ._models_cpp import sequential_sweep
except ImportError:
    sequential_sweep = None


try:
    from ._models_cpp import sequential_fit
except ImportError:
    sequential_fit = None


try:
    from ._models_cpp import sequential_bilinear_lookup
except ImportError:
    sequential_bilinear_lookup = False


try:
    from ._models_cpp import fine_core_lookup
except ImportError:
    fine_core_lookup = False


@lru_cache(maxsize=1)
def _psf_types():
    # Resolve the classes after models, allfit, and groupfit finish importing.
    return {
        models.PSFGaussian: 1,
        models.PSFMoffat: 2,
        models.PSFPenny: 3,
        models.PSFGausspow: 4,
        models.Sersic: 5,
    }


def assemble(fitter, parameters, stars, *, model=False, jacobian=False,
             amplitude_design=False, centroid_residual=None):
    """Evaluate analytic group models, derivatives, and centroid updates."""
    if group_model_jacobian is None:
        return None
    psf = fitter.psf
    psf_type = _psf_types().get(type(psf))
    if psf_type is None or psf.haslookup or psf.verbose:
        return None

    return group_model_jacobian(
        fitter.x, fitter.y, fitter.invindexlist, stars, parameters,
        psf_type, psf.params, psf.radius, 4 if psf.binned is True else 1,
        model, jacobian, amplitude_design, centroid_residual,
        None if centroid_residual is None else fitter.freepars,
    )


def sweep(fitter, order, fit_pixels, residual, weights, bounds):
    """Apply one native sequential sweep when the PSF is supported."""
    if sequential_sweep is None:
        return None
    psf = fitter.psf
    psf_type = _psf_types().get(type(psf))
    if psf_type is None or psf.haslookup or psf.verbose:
        return None

    return sequential_sweep(
        fitter.x, fitter.y, fitter.invindexlist, fit_pixels, order, fitter.pars,
        residual, weights, fitter.freepars, *bounds, psf_type, psf.params,
        psf.radius, 4 if psf.binned is True else 1,
    )

def native_psf(psf, allow_bilinear):
    """Return a native model ID, integration sampling, and optional table arguments."""
    psf_type = _psf_types().get(type(psf))
    empirical = type(psf) is models.PSFEmpirical
    if psf.verbose or (psf_type is None and not empirical):
        return None
    osamp = 4 if psf.binned is True else 1
    if not empirical and not psf.haslookup:
        return psf_type, osamp, ()
    lookup = psf if empirical else psf.lookup
    core = type(lookup) is models.CoreLookup
    if core and not fine_core_lookup:
        return None
    if (not allow_bilinear or type(lookup) not in (models.PSFEmpirical, models.CoreLookup)
            or lookup._korder != 1 or lookup.haslookup):
        return None
    data = lookup._data
    if not (isinstance(data, np.ndarray) and data.ndim in (2, 3)
            and all(size >= 3 and size % 2 for size in data.shape[:2])):
        return None
    shape = lookup._shape
    if data.ndim == 3 and (data.shape[2] != 4 or shape is None
                           or len(shape) != 2 or any(size <= 0 for size in shape)):
        return None
    lookup_args = (data, *(shape if data.ndim == 3 else (0, 0)), lookup.radius)
    if core:
        lookup_args += (lookup.fine._data, lookup.full_radius, lookup.outer_radius)
    return 6 if empirical else psf_type, 1 if empirical else osamp, lookup_args


def lookup_flux_scale(psf, x, y, analytic_flux):
    """Batch the flux correction for a native analytic PSF with bilinear lookup."""
    try:
        from ._models_cpp import lookup_flux_scale as kernel
    except ImportError:
        return None
    native = native_psf(psf, sequential_bilinear_lookup)
    if native is None or not native[2] or native[0] == 6:
        return None
    psf_type, osamp, lookup_args = native
    result = kernel(x.ravel(), y.ravel(), analytic_flux, psf_type, psf.params,
                    psf.radius, osamp, *lookup_args).reshape(x.shape)
    return result.item() if result.ndim == 0 else result


def supports_sequential_fit(psf):
    return sequential_fit is not None and native_psf(psf, sequential_bilinear_lookup) is not None


def fit_sequential(fitter, order, bounds, maxiter, tolerance, reskyiter, nofreeze,
                   centroid_steps, sky_radii, reactivate, sky_tolerance):
    """Build image pixel lists and fit the PSF in one native call."""
    psf = fitter.psf
    image = fitter.image
    mask = np.empty(0, dtype=bool) if image.mask is None else image.mask
    psf_type, osamp, lookup_args = native_psf(psf, sequential_bilinear_lookup)
    return sequential_fit(
        image.data, mask, image.error, order, fitter.pars, fitter.freepars,
        *bounds, psf_type, psf.params, psf.radius, psf.npix // 2,
        fitter.fitradius, osamp, maxiter, tolerance,
        reskyiter, nofreeze, centroid_steps, *sky_radii, reactivate, sky_tolerance or 0.0,
        *lookup_args,
    )
