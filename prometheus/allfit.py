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
from dlnpyutils import utils as dln, bindata
import copy
import logging
import time
import matplotlib
import sep
from astropy.stats import sigma_clipped_stats
from . import leastsquares as lsq
from . import groupfit, groupfit_cpp, utils
from .ccddata import CCDData,BoundingBox
from .groupstars import DAOGroup
#from photutils.psf.groupstars import DAOGroup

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

    def sweep_stars(self, bounds, maxiter, minpercdiff, reskyiter):
        """Sweep over stars, applying each accepted model change immediately."""
        order = np.argsort(-self.staramp, kind="stable")
        fit_pixels = []
        for x, y, footprint in zip(self.xlist0, self.ylist0, self.invindexlist):
            pixels = np.searchsorted(self.ind1, np.ravel_multi_index((y, x), self.image.shape))
            fit_pixels.append(np.intersect1d(pixels, footprint, assume_unique=True))
        weights = 1.0 / self.errflatten**2
        root_weights = np.sqrt(weights)
        residual = self.imflatten - self.skyflatten - self.pars[-1]
        for star in order:
            pixels = self.invindexlist[star]
            residual[pixels] -= self.psf(self.x[pixels], self.y[pixels], self.starpars[star])

        self.niter = 0
        for sweep in range(1, maxiter + 1):
            self.niter = sweep
            native = groupfit_cpp.sweep(self, order, fit_pixels, residual, weights, bounds)
            if native is None:
                largest_change = self._sweep_python(
                    order, fit_pixels, residual, weights, root_weights, bounds,
                )
            else:
                parameters, residual, largest_change = native
                self.pars[:] = parameters

            if not self.freezepars[-1]:
                delta = np.clip(np.average(residual, weights=weights), -10.0, 10.0)
                largest_change = max(largest_change, 100 * abs(delta) / max(abs(self.pars[-1]), 1))
                self.pars[-1] += delta
                residual -= delta

            # Revisit every star on each sweep because neighbors change its residual.
            if reskyiter > 0 and sweep % reskyiter == 0:
                old_sky = self.skyflatten.copy()
                self.sky()
                sky_change = old_sky - self.skyflatten
                residual += sky_change
                sky_scale = max(np.median(np.abs(old_sky)), 1.0)
                largest_change = max(largest_change, 100 * np.max(np.abs(sky_change)) / sky_scale)
            if largest_change <= minpercdiff:
                break

    def _sweep_python(self, order, fit_pixels, residual, weights, root_weights, bounds):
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
            if old[0] == 0:
                # Evaluate the amplitude derivative at unit amplitude to avoid
                # model / amplitude in PSF implementations. At zero amplitude
                # the spatial derivatives are zero.
                _, jac = self.psf.jac((x, y), 1.0, *old[1:], retmodel=True)
                jac[:, 1:] = 0
                model = self.psf(x, y, old)
            else:
                model, jac = self.psf.jac((x, y), *old, retmodel=True)
            weight = weights[pixels]
            root_weight = root_weights[pixels]
            target = residual[pixels] + model
            step = np.zeros(3)
            step[free] = np.linalg.lstsq(
                jac[:, free] * root_weight[:, None],
                residual[pixels] * root_weight, rcond=None,
            )[0]
            step[~np.isfinite(step)] = 0
            lower, upper = (bound[columns][free] for bound in bounds)
            limits = np.array([max(abs(old[0]) * 0.25, 1), 0.2, 0.2])[free]

            def trial(fraction):
                pars = old.copy()
                limited_step = np.clip(fraction * step[free], -limits, limits)
                pars[free] = np.clip(old[free] + limited_step, lower, upper)
                prediction = self.psf(x, y, pars)
                return np.sum((target - prediction)**2 * weight), pars

            start_cost = np.sum(residual[pixels]**2 * weight)
            midpoint, endpoint = trial(0.5), trial(1.0)
            alpha = dln.quadratic_bisector(
                np.array([0.0, 0.5, 1.0]),
                np.array([start_cost, midpoint[0], endpoint[0]]),
            )
            candidates = [(start_cost, old), midpoint, endpoint]
            if np.isfinite(alpha) and 0 < alpha < 1:
                candidates.append(trial(alpha))
            _, best = min(candidates, key=lambda result: result[0])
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
                    minpercdiff, reskyiter, skyfit, verbose):
    local_cat = cat.copy()
    x0 = image.bbox.xrange[0]
    y0 = image.bbox.yrange[0]
    local_cat['x'] -= x0
    local_cat['y'] -= y0
    fitter = _SequentialFitter(psf, image, local_cat, fitradius=fitradius)
    fitter.freezepars[-1] = not skyfit
    if not recenter:
        fitter.freezepars[1::3] = True
        fitter.freezepars[2::3] = True
    bounds = fitter.mkbounds(fitter.pars, image.shape, xoff=2)
    fitter.sweep_stars(bounds, maxiter, minpercdiff, reskyiter)
    out, model = groupfit._fit_results(fitter, local_cat, full_residual=True, verbose=verbose)
    out['x'] += x0
    out['y'] += y0
    return out, model, fitter.skyim + fitter.pars[-1]


def fit(psf,image,cat,method='qr',fitradius=None,recenter=True,maxiter=10,minpercdiff=0.5,
        reskyiter=2,nofreeze=False,skyfit=True,verbose=False):
    """
    Fit PSF to all stars in an image.

    To pre-group the stars, add a "group_id" in the input catalog.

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
    fitradius : float, optional
       The fitting radius in pixels.  By default the PSF FWHM is used.
    recenter : boolean, optional
       Allow the centroids to be fit.  Default is True.
    maxiter : int, optional
       Maximum number of iterations to allow.  Only for methods "qr" or "svd".
       Default is 10.
    minpercdiff : float, optional
       Minimum percent change in the parameters to allow until the solution is
       considered converged and the iteration loop is stopped.  Only for methods
       "qr" and "svd".  Default is 0.5.
    reskyiter : int, optional
       After how many iterations to re-calculate the sky background. Default is 2.
    nofreeze : boolean, optional
       Do not freeze any parameters even if they have converged. Default is False.
       The sequential solver always revisits all stars until the sweep converges.
    skyfit : boolean, optional
       Fit a constant sky offset with the stellar parameters.  Default is True.
    verbose : boolean, optional
       Verbose output.

    Returns
    -------
    out : table
       Table of best-fitting parameters for each star.
       id, amp, amp_error, x, x_err, y, y_err, sky
    model : numpy array
       Best-fitting model of the stars and sky background.

    Example
    -------

    outcat,model = fit(psf,image,cat,groups)

    """

    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging       
    start = time.time()
    
    # Check input catalog
    for n in ['x','y']:
        if n not in cat.keys():
            raise ValueError('Cat must have x and y columns')

    # Check the method
    method = str(method).lower()    
    if method not in ['cholesky','svd','qr','sparse','htcen','curve_fit','sequential']:
        raise ValueError('Only cholesky, svd, qr, sparse, htcen, curve_fit or sequential methods currently supported')
        
    nstars = np.array(cat).size
    ny,nx = image.data.shape
    
    # Groups
    if 'group_id' not in cat.keys():
        daogroup = DAOGroup(crit_separation=2.5*psf.fwhm())
        starlist = cat.copy()
        starlist['x_0'] = cat['x']
        starlist['y_0'] = cat['y']
        # THIS TAKES ~4 SECONDS!!!!!! WAY TOO LONG!!!!
        star_groups = daogroup(starlist)
        cat['group_id'] = star_groups['group_id']

    # Star index
    starindex = dln.create_index(np.array(cat['group_id']))        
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
        if 'amp' not in inpcat.columns:
            # Estimate amp from flux and fwhm
            # area under 2D Gaussian is 2*pi*A*sigx*sigy
            if 'fwhm' in inpcat.columns:
                amp = inpcat['flux']/(2*np.pi*(inpcat['fwhm']/2.35)**2)
            else:
                amp = inpcat['flux']/(2*np.pi*(psf.fwhm()/2.35)**2)                
            staramp = np.maximum(amp,0)   # make sure it's positive
            inpcat['amp'] = staramp
        
        if verbose:
            print('-- Group '+str(grp)+'/'+str(len(groups))+' : '+str(nind)+' star(s) --')
        
        # Single Star
        if nind==1 and method != 'sequential':
            inpcat = [inpcat['amp'][0],inpcat['x'][0],inpcat['y'][0]]
            out,model = psf.fit(resid,inpcat,niter=3,verbose=verbose,retfullmodel=True,recenter=recenter)
            model.data -= out['sky']   # remove sky
            outmodel.data[model.bbox.slices] += model.data
            outsky.data[model.bbox.slices] = out['sky']

        # Group
        else:
            bbox = cutoutbbox(image,psf,inpcat)
            if method == 'sequential':
                out, model, sky = _fit_sequential(
                    psf, resid[bbox.slices], inpcat, fitradius=fitradius, recenter=recenter,
                    maxiter=maxiter, minpercdiff=minpercdiff, reskyiter=reskyiter,
                    skyfit=skyfit, verbose=verbose,
                )
            else:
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
