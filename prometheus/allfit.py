#!/usr/bin/env python

"""ALLFIT.PY - Fit PSF to all stars in an image

"""

__authors__ = 'David Nidever <dnidever@montana.edu?'
__version__ = '20210908'  # yyyymmdd


import os
import sys
import numpy as np
import scipy
import warnings
from astropy.io import fits
from astropy.table import Table
import astropy.units as u
from scipy.optimize import curve_fit, least_squares
from scipy.interpolate import interp1d
from scipy import sparse
#from astropy.nddata import CCDData as CCD,StdDevUncertainty
import copy
import logging
import time
from astropy.stats import sigma_clipped_stats
from . import leastsquares as lsq
from . import groupfit, groupfit_cpp, utils
from .ccddata import CCDData,BoundingBox
from .groupstars import DAOGroup

# Fit a PSF model to all stars in an image

def cutoutbbox(image,psf,cat):
    """ Get image cutout that covers that catalog of stars."""
    ny,nx = image.shape
    hpsfpix = psf.npix//2
    xmin = np.min(cat['x'])
    xmax = np.max(cat['x'])
    ymin = np.min(cat['y'])
    ymax = np.max(cat['y'])    

    xlo = np.maximum(int(np.round(xmin)-hpsfpix),0)
    xhi = np.minimum(int(np.round(xmax)+hpsfpix),nx)
    ylo = np.maximum(int(np.round(ymin)-hpsfpix),0)
    yhi = np.minimum(int(np.round(ymax)+hpsfpix),ny)

    return BoundingBox(xlo,xhi,ylo,yhi)
    
    
class _SequentialFitter(groupfit.GroupFitter):
    """Allfit's star-by-star fitter, sharing pixel geometry and PSF assembly."""

    @property
    def modelim(self):
        if hasattr(self, "_native_model"):
            return self._native_model
        return super().modelim

    def _local_sky_offsets(self, centers, radii):
        """Median residual in each star's unmasked sky annulus."""
        residual = self.image.data - self.modelim - self.skyim
        usable = np.isfinite(residual)
        if self.image.mask is not None:
            usable &= ~self.image.mask
        inner, outer = radii
        offsets = np.zeros(self.nstars)
        for i, (xc, yc) in enumerate(centers):
            x0, x1 = max(0, int(np.ceil(xc - outer))), min(self.nx, int(np.floor(xc + outer)) + 1)
            y0, y1 = max(0, int(np.ceil(yc - outer))), min(self.ny, int(np.floor(yc + outer)) + 1)
            y, x = np.ogrid[y0:y1, x0:x1]
            rr = (x - xc)**2 + (y - yc)**2
            keep = (rr > inner**2) & (rr <= outer**2) & usable[y0:y1, x0:x1]
            if np.count_nonzero(keep) >= 12:
                offsets[i] = np.median(residual[y0:y1, x0:x1][keep])
        return offsets

    def _sky_change(self, old_sky, old_offsets, fit_pixels, weights):
        """Measure spatial and local sky changes in noise units."""
        delta = self.skyim - old_sky
        error = self.image.error
        valid = np.isfinite(error) & (error > 0) & np.isfinite(delta)
        if self.image.mask is not None:
            valid &= ~self.image.mask
        by, bx = max(self.ny // 10, 64), max(self.nx // 10, 64)
        largest_region = 0.0
        for y in range(0, self.ny, by):
            for x in range(0, self.nx, bx):
                box = np.s_[y:y+by:16, x:x+bx:16]
                usable = valid[box]
                values = np.sort(np.abs(delta[box][usable]) / error[box][usable])
                if len(values):
                    largest_region = max(largest_region, values[len(values) // 2])
        score = []
        fit_delta = delta.ravel()[self.ind1]
        for pixels, offset in zip(fit_pixels, self.sky_offsets - old_offsets):
            if not len(pixels):
                continue
            weight = weights[pixels]
            usable = np.isfinite(weight) & np.isfinite(fit_delta[pixels] + offset)
            if np.any(usable):
                score.append(max(abs(offset) * np.sqrt(weight[usable].sum() / len(pixels)),
                                 np.linalg.norm(np.sqrt(weight[usable]) *
                                                (fit_delta[pixels][usable] + offset))))
        return max(largest_region, np.quantile(score, 0.99, method="lower")) if score else largest_region

    def _sky_model_moved(self, previous):
        current = self.starpars
        x = np.clip(np.rint(previous[:, 1]).astype(int), 0, self.nx - 1)
        y = np.clip(np.rint(previous[:, 2]).astype(int), 0, self.ny - 1)
        noise = self.image.error[y, x]
        change = abs(current[:, 0] - previous[:, 0]) + np.maximum(current[:, 0], previous[:, 0]) * (
            np.linalg.norm(current[:, 1:] - previous[:, 1:], axis=1) / max(self.fitradius, 1.0))
        return np.any((noise > 0) & (change > 2 * noise))

    def sweep_stars(self, bounds, maxiter, minpercdiff, reskyiter, nofreeze=False, centroid_steps=1, skyfit=False, reactivate=False,
                    sky_tolerance=None):
        """Sweep over stars, applying each accepted model change immediately."""
        order = np.argsort(-self.staramp, kind="stable")
        fwhm = self.psf.fwhm()
        sky_inner = max(self.fitradius, 2 * fwhm)
        sky_radii = (sky_inner, sky_inner + fwhm) if skyfit else (0.0, 0.0)
        if groupfit_cpp.supports_sequential_fit(self.psf):
            result = groupfit_cpp.fit_sequential(
                self, order, bounds, maxiter, minpercdiff, reskyiter, nofreeze, centroid_steps, sky_radii, reactivate, sky_tolerance,
            )
            (pars, self.skyim, self._native_model, self.niter, self._native_errors,
             last_sweep, self.sky_offsets, self._native_fit_statistics, self.sky_refresh_sweeps) = result
            self.starniter[:] = last_sweep
            self.pars[:] = pars
            return

        fit_pixels = []
        for x, y, footprint in zip(self.xlist0, self.ylist0, self.invindexlist):
            pixels = np.searchsorted(self.ind1, np.ravel_multi_index((y, x), self.image.shape))
            fit_pixels.append(np.intersect1d(pixels, footprint, assume_unique=True))
        weights = 1.0 / self.errflatten**2
        root_weights = np.sqrt(weights)
        centers = self.starpars[:, 1:].copy()
        self.sky_offsets = self._local_sky_offsets(centers, sky_radii) if skyfit else np.zeros(self.nstars)
        residual = self.imflatten - self.skyflatten
        for star in order:
            pixels = self.invindexlist[star]
            residual[pixels] -= self.psf(self.x[pixels], self.y[pixels], self.starpars[star])

        self.niter = 0
        active = np.ones(self.nstars, dtype=bool)
        linearizations = [None] * self.nstars if reactivate else None
        last_sky_refresh = 0
        self.sky_refresh_sweeps = []
        stable_refreshes = 0
        sky_settled = False
        older_sky = None
        sky_reference = None
        for sweep in range(1, maxiter + 1):
            self.niter = sweep
            largest_change = self._sweep_python(
                order[active[order]], fit_pixels, residual, weights, root_weights, bounds,
                centroid_steps, minpercdiff * 0.01, self.sky_offsets,
            )

            # Refresh the shared sky on the requested cadence.
            if reskyiter > 0 and sweep % reskyiter == 0 and (
                not sky_settled or self._sky_model_moved(sky_reference)
            ):
                if sky_settled:
                    stable_refreshes = 0
                    sky_settled = False
                last_sky_refresh = sweep
                self.sky_refresh_sweeps.append(sweep)
                old_map, old_offsets = self.skyim, self.sky_offsets
                old_sky = self.skyflatten.copy()
                self.sky()
                sky_change = old_sky - self.skyflatten
                residual += sky_change
                sky_scale = max(np.median(np.abs(old_sky)), 1.0)
                largest_change = max(largest_change, 100 * np.max(np.abs(sky_change)) / sky_scale)
                if skyfit:
                    self.sky_offsets = self._local_sky_offsets(centers, sky_radii)
                    offset_change = np.abs(self.sky_offsets - old_offsets) / np.maximum(np.abs(old_offsets), 1)
                    largest_change = max(largest_change, 100 * np.max(offset_change))
                if sky_tolerance is not None:
                    stable = self._sky_change(old_map, old_offsets, fit_pixels, weights) <= sky_tolerance
                    if stable and older_sky is not None:
                        stable = self._sky_change(*older_sky, fit_pixels, weights) <= sky_tolerance
                    stable_refreshes = stable_refreshes + 1 if stable else 0
                    sky_settled = stable_refreshes >= 2
                    older_sky = old_map, old_offsets
                    if sky_settled:
                        sky_reference = self.starpars.copy()
            self.starniter[active] = sweep
            if nofreeze:
                if largest_change <= minpercdiff and (
                    sky_tolerance is None or reskyiter <= 0 or reskyiter > maxiter
                    or last_sky_refresh == sweep or (sky_settled and not self._sky_model_moved(sky_reference))
                ):
                    break
                continue

            for star, pixels in enumerate(fit_pixels):
                if not active[star] and not reactivate:
                    continue
                columns = slice(3 * star, 3 * star + 3)
                pars = self.pars[columns]
                if active[star]:
                    free = self.freepars[columns].copy()
                    amp, x, y = pars
                    if amp == 0:
                        free[1:] = False
                        amp = 1.0
                    projector = None
                    if np.any(free) and len(pixels) >= np.count_nonzero(free):
                        jac = self.psf.jac((self.x[pixels], self.y[pixels]), amp, x, y)[:, free]
                        weighted = jac * root_weights[pixels, None]
                        if np.isfinite(weighted).all():
                            u, singular, vt = np.linalg.svd(weighted, full_matrices=False)
                            threshold = np.finfo(float).eps * max(weighted.shape) * singular[0]
                            if singular[-1] > threshold:
                                projector = (vt.T / singular) @ u.T
                    if reactivate:
                        linearizations[star] = free, projector
                else:
                    free, projector = linearizations[star]
                if projector is None:
                    active[star] = bool(len(pixels) and np.any(free))
                    continue
                # Project the current residual onto the star's fit parameters.
                # This includes sky/neighbor changes since the star's last update.
                step = projector @ (root_weights[pixels] * (residual[pixels] - self.sky_offsets[star]))
                lower, upper = (bound[columns][free] for bound in bounds)
                step = np.clip(step, lower - pars[free], upper - pars[free])
                tolerance = np.full(3, minpercdiff * 0.01)
                amplitude_scale = max(pars[0], 0.0001)
                if free[0]:
                    amplitude_scale = max(amplitude_scale, 20 * np.linalg.norm(projector[0]))
                tolerance[0] *= amplitude_scale
                active[star] = not np.all(np.abs(step) <= tolerance[free])
            if not active.any() and (
                reskyiter <= 0 or reskyiter > maxiter or last_sky_refresh == sweep
                or (sky_settled and not self._sky_model_moved(sky_reference))
            ):
                break

    def parameter_errors(self):
        """Estimate local errors with neighboring stars and sky held fixed."""
        if hasattr(self, "_native_errors"):
            return self._native_errors
        errors = np.zeros_like(self.pars)
        free_parameters = self.freepars
        pixel_errors = self.image.error
        for star, (x, y) in enumerate(zip(self.xlist0, self.ylist0)):
            columns = slice(3 * star, 3 * star + 3)
            free = free_parameters[columns].copy()
            error = errors[columns]
            error[free] = np.nan
            amp, xc, yc = self.starpars[star]
            if amp == 0:
                # At zero amplitude, the position is unidentifiable. Evaluate
                # the amplitude derivative at unit amplitude.
                free[1:] = False
                amp = 1.0
            if not np.any(free) or x.size < np.count_nonzero(free):
                continue
            jac = self.psf.jac((x, y), amp, xc, yc)[:, free]
            weighted = jac / pixel_errors[y, x, None]
            if not np.isfinite(weighted).all():
                continue
            _, singular_values, vt = np.linalg.svd(weighted, full_matrices=False)
            threshold = np.finfo(float).eps * max(weighted.shape) * singular_values[0]
            if singular_values[-1] > threshold:
                error[free] = np.linalg.norm(vt.T / singular_values, axis=1)
        return errors

    def _sweep_python(self, order, fit_pixels, residual, weights, root_weights, bounds,
                      centroid_steps=1, centroid_tolerance=0.0, sky_offsets=None):
        """Reference sweep for unsupported PSFs or ill-conditioned local solves."""
        largest_change = 0.0
        for star in order:
            columns = slice(3 * star, 3 * star + 3)
            free = self.freepars[columns]
            pixels = fit_pixels[star]
            if not np.any(free) or pixels.size == 0:
                continue

            old = self.pars[columns].copy()
            x, y = self.x[pixels], self.y[pixels]
            weight = weights[pixels]
            root_weight = root_weights[pixels]
            local_residual = residual[pixels]
            if sky_offsets is not None:
                local_residual = local_residual - sky_offsets[star]
            target = local_residual + self.psf(x, y, old)
            lower, upper = (bound[columns] for bound in bounds)
            positions = free[1:]

            def fit_at(pars, differentiate=False):
                pars = pars.copy()
                pars[0] = 1.0
                if differentiate:
                    unit, jac = self.psf.jac((x, y), *pars, retmodel=True)
                    supported = (x - pars[1])**2 + (y - pars[2])**2 <= self.psf.radius**2
                    unit = np.where(supported, unit, 0.0)
                    jac = np.where(supported[:, None], jac[:, 1:][:, positions], 0.0)
                else:
                    unit = self.psf(x, y, pars)
                    jac = None
                weighted_unit = weight * unit
                denominator = weighted_unit @ unit
                unconstrained = (weighted_unit @ target) / denominator if denominator > 0 else old[0]
                pars[0] = np.clip(unconstrained, lower[0], upper[0]) if free[0] else old[0]
                error = target - pars[0] * unit
                if differentiate:
                    derivative = pars[0] * jac
                    if free[0] and denominator > 0 and lower[0] < unconstrained < upper[0]:
                        amplitude_derivative = ((weight * (error - pars[0] * unit)) @ jac) / denominator
                        derivative += unit[:, None] * amplitude_derivative
                else:
                    derivative = None
                return np.sum(weight * error**2), pars, error, derivative

            best = old
            best_cost = np.sum(weight * local_residual**2)
            step_limit = 1.0
            for correction in range(centroid_steps):
                center_cost, center, error, jac = fit_at(best, differentiate=positions.any())
                if center_cost <= best_cost:
                    best_cost, best = center_cost, center
                if not positions.any() or center[0] == 0:
                    break

                weighted_jac = jac * root_weight[:, None]
                weighted_error = error * root_weight
                step = np.linalg.lstsq(weighted_jac, weighted_error, rcond=None)[0]
                step = np.clip(step, -step_limit, step_limit)
                position = center[1:][positions]
                lo, hi = lower[1:][positions], upper[1:][positions]
                if correction and np.max(np.abs(np.clip(position + step, lo, hi) - position)) <= centroid_tolerance:
                    break

                def trial(fraction):
                    pars = center.copy()
                    pars[1:][positions] = np.clip(position + fraction * step, lo, hi)
                    cost, pars, _, _ = fit_at(pars)
                    return cost, pars

                midpoint, endpoint = trial(0.5), trial(1.0)
                candidates = [(best_cost, best), midpoint, endpoint]
                alpha = utils.quadratic_bisector(
                    np.array([0.0, 0.5, 1.0]),
                    np.array([center_cost, midpoint[0], endpoint[0]]),
                )
                if np.isfinite(alpha) and 0 < alpha < 1:
                    candidates.append(trial(alpha))
                if min(cost for cost, _ in candidates) >= center_cost:
                    candidates.append(trial(0.25))
                best_cost, best = min(candidates, key=lambda result: result[0])
                if np.array_equal(best[1:], center[1:]):
                    break
                modeled_change = weighted_jac @ (best[1:][positions] - position)
                predicted = (2 * weighted_error - modeled_change) @ modeled_change
                if predicted <= 0 or center_cost - best_cost < 0.25 * predicted:
                    step_limit *= 0.5
            if np.array_equal(best, old):
                continue

            footprint = self.invindexlist[star]
            fx, fy = self.xlist[star], self.ylist[star]
            residual[footprint] += self.psf(fx, fy, old) - self.psf(fx, fy, best)
            self.pars[columns] = best
            change = np.abs(best - old)
            change[0] /= max(old[0], 0.0001)
            largest_change = max(largest_change, 100 * change.max())
        return largest_change

def _fit_sequential(psf, image, cat, *, fitradius, recenter, maxiter,
                    minpercdiff, reskyiter, skyfit, nofreeze, verbose, centroid_steps, reactivate, sky_tolerance):
    local_cat = cat.copy()
    x0 = image.bbox.xrange[0]
    y0 = image.bbox.yrange[0]
    local_cat['x'] -= x0
    local_cat['y'] -= y0
    native = groupfit_cpp.supports_sequential_fit(psf)
    fitter = _SequentialFitter(
        psf, image, local_cat, fitradius=fitradius,
        initialize_sky=not native, initialize_geometry=not native,
    )
    fitter.freezepars[-1] = True
    if not recenter:
        fitter.freezepars[1::3] = True
        fitter.freezepars[2::3] = True
    # Fitting pixels are selected around the initial centroid. Keep every
    # trial inside that circle, including after repeated local corrections.
    xoff = min(2.0, fitter.fitradius / np.sqrt(2.0))
    bounds = fitter.mkbounds(fitter.pars, image.shape, xoff=xoff)
    bounds[1][1::3] = np.minimum(fitter.starxcen + xoff, image.shape[1] - 1)
    bounds[1][2::3] = np.minimum(fitter.starycen + xoff, image.shape[0] - 1)
    fitter.sweep_stars(bounds, maxiter, minpercdiff, reskyiter, nofreeze=nofreeze,
                       centroid_steps=centroid_steps, skyfit=skyfit, reactivate=reactivate, sky_tolerance=sky_tolerance)
    x = np.clip(np.rint(fitter.starxcen).astype(int), 0, fitter.nx - 1)
    y = np.clip(np.rint(fitter.starycen).astype(int), 0, fitter.ny - 1)
    fitter.starsky[:] = fitter.skyim[y, x]
    errors = fitter.parameter_errors()
    out, model = groupfit._fit_results(
        fitter, local_cat, perror=errors, full_residual=True, verbose=verbose,
        sky_offsets=fitter.sky_offsets, statistics=getattr(fitter, "_native_fit_statistics", None),
    )
    out.meta["sky_refresh_sweeps"] = fitter.sky_refresh_sweeps
    out['x'] += x0
    out['y'] += y0
    return out, model, CCDData(fitter.skyim, bbox=image.bbox, unit=image.unit)


def _seed_amplitudes(catalog, psf):
    if 'amp' not in catalog.columns:
        fwhm = catalog['fwhm'] if 'fwhm' in catalog.columns else psf.fwhm()
        catalog['amp'] = np.maximum(catalog['flux'] / (2 * np.pi * (fwhm / 2.35)**2), 0)


def fit(psf,image,cat,method='qr',fitradius=None,recenter=True,maxiter=None,minpercdiff=0.5,
        reskyiter=2,nofreeze=False,skyfit=True,verbose=False, *, centroid_steps=1, reactivate=False, sky_tolerance=0.1):
    """
    Fit PSF to all stars in an image.

    To pre-group stars for a grouped method, add a "group_id" to the catalog.
    The sequential method fits the entire catalog through one shared residual.

    Parameters
    ----------
    psf : PSF object
       PSF object with initial parameters to use.
    image : CCDData object
       Image to use to fit PSF model to stars.
    cat : table
       Catalog with initial amp/x/y values for the stars to use to fit the PSF.
       To pre-group the stars, add a "group_id" in the catalog.
    method : str, optional
       Method to use for solving the non-linear least squares problem: "cholesky",
       "qr", "svd", "sparse", "htcen", "curve_fit", or "sequential". Default is "qr".
       "sequential" updates the shared residual after each star.
       Sequential errors use local fitting pixels with neighbors and sky held fixed.
    fitradius : float, optional
       The fitting radius in pixels.  By default the PSF FWHM is used.
    recenter : boolean, optional
       Allow the centroids to be fit.  Default is True.
    maxiter : int, optional
       Maximum iterations. Defaults to 30 sweeps for sequential fitting and
       10 iterations for the other methods.
    minpercdiff : float, optional
       Minimum percent change in the parameters to allow until the solution is
       considered converged and the iteration loop is stopped. Default is 0.5.
       Sequential freezing applies this tolerance to the projected next step,
       with a noise-scaled amplitude threshold of 0.1 local standard errors
       at the default setting. Both thresholds scale with minpercdiff.
    centroid_steps : int, optional
       Maximum local centroid corrections per star visit in sequential fitting.
       Defaults to one. Set to two or three to refine the centroid further
       with the current sky and neighboring stars held fixed.
    reskyiter : int, optional
       After how many iterations to re-calculate the sky background. Default is 2.
    sky_tolerance : float, optional
       Enable adaptive sky refreshes in sequential mode. The positive
       tolerance is expressed in noise units. Two stable refreshes pause sky
       updates until a substantial stellar model change. The default is
       0.1. Set to None to use the fixed reskyiter cadence.
    nofreeze : boolean, optional
       Do not freeze any parameters even if they have converged. Default is False.
    reactivate : boolean, optional
       In sequential fitting, check frozen stars for parameter shifts caused
       by changes in the local residual and resume fitting if needed.
       Default is False. Ignored when nofreeze=True.
    skyfit : boolean, optional
       Estimate a sky offset for each star in sequential mode, or fit a
       constant offset per group in the grouped solver. Default is True.
       Sequential offsets come from the median of the star-subtracted image
       minus the spatial sky in a local annulus. The returned sky image contains
       the spatial map and the catalog sky includes the local offset.
    verbose : boolean, optional
       Verbose output.

    Returns
    -------
    out : table
       Table of best-fitting parameters for each star.
       id, amp, amp_error, x, x_err, y, y_err, sky
    model : CCDData
       Best-fitting stellar model.
    sky : CCDData
       Sky image. In sequential mode this is the spatial sky map.

    Example
    -------

    outcat, model, sky = fit(psf, image, cat, method="sequential")

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging       
    start = time.time()
    
    # Check input catalog
    for n in ['x','y']:
        if n not in cat.keys():
            raise ValueError('Cat must have x and y columns')

    # Check the method
    method = str(method).lower()
    if method == 'sequential' and (
        not isinstance(centroid_steps, (int, np.integer)) or centroid_steps < 1
    ):
        raise ValueError("centroid_steps must be a positive integer")
    if method == 'sequential' and sky_tolerance is not None and (
        not np.isfinite(sky_tolerance) or sky_tolerance <= 0
    ):
        raise ValueError("sky_tolerance must be finite and positive")
    if method not in ['cholesky','svd','qr','sparse','htcen','curve_fit','sequential']:
        raise ValueError('Only cholesky, svd, qr, sparse, htcen, curve_fit or sequential methods currently supported')
        
    if maxiter is None:
        maxiter = 30 if method == 'sequential' else 10

    if method == 'sequential' and len(cat):
        inpcat = cat.copy()
        _seed_amplitudes(inpcat, psf)
        out, model, sky = _fit_sequential(
            psf, image, inpcat, fitradius=fitradius, recenter=recenter, maxiter=maxiter,
            minpercdiff=minpercdiff, reskyiter=reskyiter, skyfit=skyfit, nofreeze=nofreeze,
            verbose=verbose, centroid_steps=centroid_steps, reactivate=reactivate,
            sky_tolerance=sky_tolerance,
        )
        out['group_id'] = np.zeros(len(out), dtype=int)
        out['ngroup'] = np.full(len(out), len(out), dtype=int)
        if verbose:
            print('dt = %.2f sec' % (time.time()-start))
        return out, model, sky

    nstars = np.array(cat).size
    ny,nx = image.data.shape
    
    if method == 'sequential':
        groups = []  # Empty sequential catalog.
    else:
        if 'group_id' not in cat.keys():
            daogroup = DAOGroup(crit_separation=2.5*psf.fwhm())
            starlist = cat.copy()
            starlist['x_0'] = cat['x']
            starlist['y_0'] = cat['y']
            star_groups = daogroup(starlist)
            cat['group_id'] = star_groups['group_id']
        starindex = utils.create_index(np.array(cat['group_id']))
        groups = starindex['value']
    ngroups = len(groups)
    if verbose:
        print(str(ngroups)+' star groups')
        
    # Initialize catalog
    dt = np.dtype([('id',int),('amp',float),('amp_error',float),('x',float),
                   ('x_error',float),('y',float),('y_error',float),('sky',float),
                   ('flux',float),('flux_error',float),('mag',float),('mag_error',float),
                   ('niter',int),('group_id',int),('ngroup',int),('rms',float),('chisq',float)])
    outcat = np.zeros(nstars,dtype=dt)
    outcat = Table(outcat)
    if 'id' in cat.keys():
        outcat['id'] = cat['id']
    else:
        outcat['id'] = np.arange(nstars)+1
        
    # Group Loop
    #---------------
    resid = image.copy()
    outmodel = CCDData(np.zeros(image.shape),bbox=image.bbox,unit=image.unit)
    outsky = CCDData(np.zeros(image.shape),bbox=image.bbox,unit=image.unit)    
    for g,grp in enumerate(groups):
        ind = starindex['index'][starindex['lo'][g]:starindex['hi'][g]+1]
        nind = len(ind)
        inpcat = cat[ind].copy()
        _seed_amplitudes(inpcat, psf)

        if verbose:
            print('-- Group '+str(grp)+'/'+str(len(groups))+' : '+str(nind)+' star(s) --')
        
        # Single Star
        if nind==1:
            inpcat = [inpcat['amp'][0],inpcat['x'][0],inpcat['y'][0]]
            out,model = psf.fit(resid,inpcat,niter=3,verbose=verbose,retfullmodel=True,recenter=recenter)
            model.data -= out['sky']   # remove sky
            outmodel.data[model.bbox.slices] += model.data
            outsky.data[model.bbox.slices] = out['sky']

        # Group
        else:
            bbox = cutoutbbox(image,psf,inpcat)
            out,model,sky = groupfit.fit(psf,resid[bbox.slices],inpcat,method=method,fitradius=fitradius,
                                         recenter=recenter,maxiter=maxiter,minpercdiff=minpercdiff,
                                         reskyiter=reskyiter,nofreeze=nofreeze,verbose=verbose,
                                         skyfit=skyfit,absolute=True)
            outmodel.data[model.bbox.slices] += model.data
            outsky.data[model.bbox.slices] = sky
            
        # Subtract the best model for the group/star
        resid[model.bbox.slices].data -= model.data
        
        # Put in catalog
        cols = ['amp','amp_error','x','x_error','y','y_error',
                'sky','flux','flux_error','mag','mag_error','niter','rms','chisq']
        for c in cols:
            outcat[c][ind] = out[c]
        outcat['group_id'][ind] = grp
        outcat['ngroup'][ind] = nind
        outcat = Table(outcat)
        
    if verbose:
        print('dt = %.2f sec' % (time.time()-start))
    
    return outcat,outmodel,outsky
