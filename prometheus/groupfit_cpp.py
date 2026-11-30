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

def supports_sequential_fit(psf):
    return (sequential_fit is not None and type(psf) in _psf_types()
            and not psf.haslookup and not psf.verbose)


def fit_sequential(fitter, order, bounds, maxiter, tolerance, reskyiter, nofreeze,
                   centroid_steps, sky_radii, reactivate, sky_tolerance):
    """Build image pixel lists and fit an analytic PSF in one native call."""
    psf = fitter.psf
    image = fitter.image
    mask = np.empty(0, dtype=bool) if image.mask is None else image.mask
    return sequential_fit(
        image.data, mask, image.error, order, fitter.pars, fitter.freepars,
        *bounds, _psf_types()[type(psf)], psf.params, psf.radius, psf.npix // 2,
        fitter.fitradius, 4 if psf.binned is True else 1, maxiter, tolerance,
        reskyiter, nofreeze, centroid_steps, *sky_radii, reactivate, sky_tolerance or 0.0,
    )
