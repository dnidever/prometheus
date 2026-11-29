#!/usr/bin/env python

"""GROUPFIT.PY - Fit groups of stars in an image

"""

__authors__ = 'David Nidever <dnidever@montana.edu?'
__version__ = '20210826'  # yyyymmdd


import os
import sys
import numpy as np
import scipy
import warnings
from astropy.io import fits
from astropy.table import Table
import astropy.units as u
from scipy.optimize import curve_fit, least_squares, line_search
from scipy.interpolate import interp1d
from scipy import sparse
#from astropy.nddata import CCDData,StdDevUncertainty
from dlnpyutils import utils as dln, bindata
import copy
import logging
import time
import matplotlib
import sep
from photutils.aperture import CircularAnnulus
from astropy.stats import sigma_clipped_stats
from . import leastsquares as lsq,utils
from .ccddata import CCDData,BoundingBox
from . import groupfit_cpp

# Fit a PSF model to multiple stars in an image

    
class GroupFitter(object):

    def __init__(self,psf,image,cat,fitradius=None,verbose=False):
        # Save the input values
        self.verbose = verbose
        self.psf = psf
        self.image = image
        self.cat = cat
        self.nstars = np.size(cat)  # number of stars
        self.niter = 0              # number of iterations in the solver
        self.npsfpix = psf.npix     # shape of PSF
        ny,nx = image.data.shape    # save image dimensions, python images are (Y,X)
        self.nx = nx
        self.ny = ny
        if fitradius is None:       # PSF fitting radius
            fitradius = psf.fwhm()
        self.fitradius = fitradius
        self.nfitpix = int(np.ceil(fitradius))  # +/- nfitpix
        # Star amps
        if 'amp' in cat.colnames:
            staramp = cat['amp'].copy()
        else:
            # estimate amp from flux and fwhm
            # area under 2D Gaussian is 2*pi*A*sigx*sigy
            if 'fwhm' in cat.columns:
                amp = cat['flux']/(2*np.pi*(cat['fwhm']/2.35)**2)
            else:
                amp = cat['flux']/(2*np.pi*(psf.fwhm()/2.35)**2)                
            staramp = np.maximum(amp,0)   # make sure it's positive
        # Initialize the parameter array
        pars = np.zeros(self.nstars*3+1,float) # amp, xcen, ycen
        pars[0:-1:3] = staramp
        pars[1:-1:3] = cat['x']
        pars[2:-1:3] = cat['y']
        pars[-1] = 0.0  # sky offset
        self.pars = pars
        # Sky and Niter arrays for the stars
        self.starsky = np.zeros(self.nstars,float)
        self.starniter = np.zeros(self.nstars,int)
        self.njaciter = 0  # initialize njaciter
        # Initialize the freezepars and freezestars arrays
        self.freezestars = np.zeros(self.nstars,bool)
        self.freezepars = np.zeros(self.nstars*3+1,bool)
        self.pixused = None   # initialize pixused
        
        # Get xdata, ydata
        bboxdata0 = []
        xlist0 = []
        ylist0 = []
        fbboxdata = []
        fxlist = []
        fylist = []
        ntotpix = 0
        hpsfnpix = self.psf.npix//2
        for i in range(self.nstars):
            xcen = self.starxcen[i]
            ycen = self.starycen[i]
            # Full PSF region
            fbbox = psf.starbbox((xcen,ycen),image.shape,hpsfnpix)
            fx,fy = psf.bbox2xy(fbbox)
            frr = np.sqrt( (fx-xcen)**2 + (fy-ycen)**2 )
            # Use image mask
            #  mask=True for bad values
            if image.mask is not None:
                fmask = (frr<=hpsfnpix) & (image.mask[fy,fx]==False)
            else:
                fmask = frr<=hpsfnpix                
            fx = fx[fmask]  # raveled
            fy = fy[fmask]
            fbboxdata.append(fbbox)
            fxlist.append(fx)
            fylist.append(fy)
            # Fitting region
            bbox = psf.starbbox((xcen,ycen),image.shape,self.nfitpix)
            x,y = psf.bbox2xy(bbox)
            rr = np.sqrt( (x-xcen)**2 + (y-ycen)**2 )
            # Use image mask
            #  mask=True for bad values
            if image.mask is not None:           
                mask = (rr<=self.fitradius) & (image.mask[y,x]==False)
            else:
                mask = rr<=self.fitradius                
            x = x[mask]  # raveled
            y = y[mask]
            ntotpix += x.size
            bboxdata0.append(bbox)  # this still includes the corners
            xlist0.append(x)
            ylist0.append(y)

        self.fxlist = fxlist  # full PSF region
        self.fylist = fylist
        self.xlist0 = xlist0  # fitting region
        self.ylist0 = ylist0
        self.bboxdata0 = bboxdata0
        
        # Combine all of the X and Y values (of the pixels we are fitting) into one array
        xall = np.zeros(ntotpix,int)
        yall = np.zeros(ntotpix,int)
        count = 0
        for i in range(self.nstars):
            n = len(xlist0[i])
            xall[count:count+n] = xlist0[i]
            yall[count:count+n] = ylist0[i]
            count += n
        
        # Create 1D unraveled indices, python images are (Y,X)
        ind1 = np.ravel_multi_index((yall,xall),image.shape)
        # Get unique indexes and inverse indices
        #   the inverse index list takes you from the duplicated pixels
        #   to the unique ones
        uind1,invindex = np.unique(ind1,return_inverse=True)
        ntotpix = len(uind1)
        y,x = np.unravel_index(uind1,image.shape)
        
        imflatten = image.data.ravel()[uind1]
        errflatten = image.error.ravel()[uind1]
        # Save information on the "flattened" arrays
        self.ntotpix = ntotpix
        self.imflatten = imflatten
        self.resflatten = imflatten.copy()
        self.errflatten = errflatten
        self.ind1 = uind1
        self.x = x
        self.y = y

        # We want to know for each star which pixels (that are being fit)
        # are affected by it (within it's full pixel list, not just
        # "its fitted pixels").
        invindexlist = []
        xlist = []
        ylist = []
        pixim = np.zeros(image.shape,bool)        
        for i in range(self.nstars):
            fx,fy = fxlist[i],fylist[i]
            # which of these are contained within the final, unique
            # list of fitted pixels (X,Y)?
            pixim[fy,fx] = True
            used, = np.where(pixim[y,x]==True)
            invindexlist.append(used)
            xlist.append(x[used])
            ylist.append(y[used])
            pixim[fy,fx] = False  # reset
        self.invindexlist = invindexlist
        self.xlist = xlist
        self.ylist = ylist
            
        #self.invindex = invindex  # takes you from duplicates to unique pixels
        #invindexlist = []
        #count = 0
        #for i in range(self.nstars):
        #    n = len(self.xlist[i])
        #    invindexlist.append(invindex[count:count+n])
        #    count += n
        #self.invindexlist = invindexlist
        
        self.bbox = BoundingBox(np.min(x),np.max(x)+1,np.min(y),np.max(y)+1)
        #self.bboxdata = bboxdata

        # Create initial sky image
        self.sky()

        
    @property
    def starpars(self):
        """ Return the [amp,xcen,ycen] parameters in [Nstars,3] array.
            You can GET a star's parameters like this:
            pars = self.starpars[4]
            You can also SET a star's parameters a similar way:
            self.starpars[4] = pars
        """
        return self.pars[0:3*self.nstars].reshape(self.nstars,3)
    
    @property
    def staramp(self):
        """ Return the best-fit amps for all stars."""
        return self.pars[0:-1:3]

    @staramp.setter
    def staramp(self,val):
        """ Set staramp values."""
        self.pars[0:-1:3] = val
    
    @property
    def starxcen(self):
        """ Return the best-fit X centers for all stars."""        
        return self.pars[1::3]

    @starxcen.setter
    def starxcen(self,val):
        """ Set starxcen values."""
        self.pars[1::3] = val
    
    @property
    def starycen(self):
        """ Return the best-fit Y centers for all stars."""        
        return self.pars[2::3]    

    @starycen.setter
    def starycen(self,val):
        """ Set starycen values."""
        self.pars[2::3] = val
    
    def sky(self,method='sep',rin=None,rout=None):
        """ (Re)calculate the sky."""
        # Remove the current best-fit model
        resid = self.image.data-self.modelim  # remove model
        # SEP smoothly varying background
        if method=='sep':
            bw = np.maximum(int(self.nx/10),64)
            bh = np.maximum(int(self.ny/10),64)
            bkg = sep.Background(resid, mask=None, bw=bw, bh=bh, fw=3, fh=3)
            self.skyim = bkg.back()
            # Calculate sky value for each star
            #  use center position
            self.starsky[:] = self.skyim[np.round(self.starycen).astype(int),np.round(self.starxcen).astype(int)]
        # Annulus aperture
        elif method=='annulus':
            if rin is None:
                rin = self.psf.fwhm()*1.5
            if rout is None:
                rout = self.psf.fwhm()*2.5
            positions = list(zip(self.starxcen,self.starycen))
            annulus = CircularAnnulus(positions,r_in=rin,r_out=rout)
            for i in range(self.nstars):
                annulus_mask = annulus[i].to_mask(method='center')
                annulus_data = annulus_mask.multiply(resid,fill_value=np.nan)
                data = annulus_data[(annulus_mask.data>0) & np.isfinite(annulus_data)]
                mean_sigclip, median_sigclip, _ = sigma_clipped_stats(data,stdfunc=dln.mad)
                self.starsky[i] = mean_sigclip
            if hasattr(self,'skyim') is False:
                self.skyim = np.zeros(self.image.shape,float)
            if self.skyim is None:
                self.skyim = np.zeros(self.image.shape,float)
            self.skyim += np.median(self.starsky)
        else:
            raise ValueError("Sky method "+method+" not supported")

    @property
    def skyflatten(self):
        """ Return the sky values for the pixels that we are fitting."""
        return self.skyim.ravel()[self.ind1]
        
    @property
    def nfreezepars(self):
        """ Return the number of frozen parameters."""
        return np.sum(self.freezepars)

    @property
    def freepars(self):
        """ Return the free parameters."""
        return ~self.freezepars
    
    @property
    def nfreepars(self):
        """ Return the number of free parameters."""
        return np.sum(self.freepars)
    
    @property
    def nfreezestars(self):
        """ Return the number of frozen stars."""
        return np.sum(self.freezestars)

    @property
    def freestars(self):
        """ Return the free stars."""
        return ~self.freezestars
    
    @property
    def nfreestars(self):
        """ Return the number of free stars."""
        return np.sum(self.freestars)    
    
    def freeze(self,pars,frzpars):
        """ Freeze stars and parameters"""
        # PARS: best-fit values of free parameters
        # FRZPARS: boolean array of which "free" parameters
        #            should now be frozen

        # Update all the free parameters
        self.pars[self.freepars] = pars

        # Update freeze values for "free" parameters
        self.freezepars[self.freepars] = frzpars   # stick in the new values for the "free" parameters
        
        # Check if we need to freeze any new parameters
        nfrz = np.sum(frzpars)
        if nfrz==0:
            return pars
        
        # Freeze new stars
        oldfreezestars = self.freezestars.copy()
        self.freezestars = np.sum(self.freezepars[0:3*self.nstars].reshape(self.nstars,3),axis=1)==3
        #self.nfreezestars = np.sum(self.freezestars)
        # Subtract model for newly frozen stars
        newfreezestars, = np.where((oldfreezestars==False) & (self.freezestars==True))
        if len(newfreezestars)>0:
            # add models to a full image
            newmodel = self.image.data.copy()*0
            for i in newfreezestars:
                # Save on what iteration this star was frozen
                self.starniter[i] = self.niter+1
                #print('freeze: subtracting model for star ',i)
                pars1 = self.pars[i*3:(i+1)*3]
                #xind = self.xlist[i]
                #yind = self.ylist[i]
                #invindex = self.invindexlist[i]
                #im1 = self.psf(xind,yind,pars1)
                #self.resflatten[invindex] -= im1
                xind = self.fxlist[i]
                yind = self.fylist[i]
                im1 = self.psf(xind,yind,pars1)
                newmodel[yind,xind] += im1
            # Only keep the pixels being fit
            #  and subtract from the residuals
            newmodel1 = newmodel.ravel()[self.ind1]
            self.resflatten -= newmodel1
                
        # Return the new array of free parameters
        frzind = np.arange(len(frzpars))[frzpars]
        pars = np.delete(pars,frzind)
        return pars
                         
    def unfreeze(self):
        """ Unfreeze all parameters and stars."""
        self.freezestars = np.zeros(self.nstars,bool)
        self.freezepars = np.zeros(self.nstars*3+1,bool)
        self.resflatten = self.imflatten.copy()


    def mkbounds(self,pars,imshape,xoff=10):
        """ Make bounds for a set of input parameters."""
        # is [amp1,xcen1,ycen1,amp2,xcen2,ycen2, ...]

        npars = len(pars)
        ny,nx = imshape
        
        # Make bounds
        lbounds = np.zeros(npars,float)
        ubounds = np.zeros(npars,float)
        lbounds[0:-1:3] = 0
        lbounds[1::3] = np.maximum(pars[1::3]-xoff,0)
        lbounds[2::3] = np.maximum(pars[2::3]-xoff,0)
        lbounds[-1] = -np.inf
        ubounds[0:-1:3] = np.inf
        ubounds[1::3] = np.maximum(pars[1::3]+xoff,nx-1)
        ubounds[2::3] = np.maximum(pars[2::3]+xoff,ny-1)
        ubounds[-1] = np.inf
        
        bounds = (lbounds,ubounds)
                 
        return bounds

    def checkbounds(self,pars,bounds):
        """ Check the parameters against the bounds."""
        # 0 means it's fine
        # 1 means it's beyond the lower bound
        # 2 means it's beyond the upper bound
        npars = len(pars)
        lbounds,ubounds = bounds
        check = np.zeros(npars,int)
        check[pars<=lbounds] = 1
        check[pars>=ubounds] = 2
        return check
        
    def limbounds(self,pars,bounds):
        """ Limit the parameters to the boundaries."""
        lbounds,ubounds = bounds
        outpars = np.minimum(np.maximum(pars,lbounds),ubounds)
        return outpars

    def limsteps(self,steps,maxsteps):
        """ Limit the parameter steps to maximum step sizes."""
        signs = np.sign(steps)
        outsteps = np.minimum(np.abs(steps),maxsteps)
        outsteps *= signs
        return outsteps

    def steps(self,pars,bounds=None,dx=0.2):
        """ Return step sizes to use when fitting the stellar parameters."""
        npars = len(pars)
        fsteps = np.zeros(npars,float)
        fsteps[0:-1:3] = np.maximum(np.abs(pars[0:-1:3])*0.25,1)
        fsteps[1::3] = dx        
        fsteps[2::3] = dx
        fsteps[-1] = 10
        return fsteps
        
    def newpars(self,pars,steps,bounds,maxsteps):
        """ Get new parameters given initial parameters, steps and constraints."""

        # Limit the steps to maxsteps
        limited_steps = self.limsteps(steps,maxsteps)
        # Make sure that these don't cross the boundaries
        lbounds,ubounds = bounds
        check = self.checkbounds(pars+limited_steps,bounds)
        # Reduce step size for any parameters to go beyond the boundaries
        badpars = (check!=0)
        # reduce the step sizes until they are within bounds
        newsteps = limited_steps.copy()
        count = 0
        maxiter = 2
        while (np.sum(badpars)>0 and count<=maxiter):
            newsteps[badpars] /= 2
            newcheck = self.checkbounds(pars+newsteps,bounds)
            badpars = (newcheck!=0)
            count += 1
            
        # Final parameters
        newpars = pars + newsteps
            
        # Make sure to limit them to the boundaries
        check = self.checkbounds(newpars,bounds)
        badpars = (check!=0)
        if np.sum(badpars)>0:
            # add a tiny offset so it doesn't fit right on the boundary
            newpars = np.minimum(np.maximum(newpars,lbounds+1e-30),ubounds-1e-30)
        return newpars
    
    @property
    def modelim(self):
        """ This returns the full image of the current best model (no sky)
            using the PARS values."""
        im = np.zeros(self.image.shape,float)
        for i in range(self.nstars):
            pars = self.pars[i*3:(i+1)*3]
            fxind = self.fxlist[i]
            fyind = self.fylist[i]
            im1 = self.psf(fxind,fyind,pars)
            im[fyind,fxind] += im1
        return im
        
    @property
    def modelflatten(self):
        """ This returns the current best model (no sky) for only the "flatten" pixels
            using the PARS values."""
        return self.model(np.arange(10),*self.pars,allparams=True,verbose=False)
        
    def model(self,x,*args,trim=False,allparams=False,verbose=None):
        """ Calculate the model for the pixels we are fitting."""
        # ALLPARAMS:  all of the parameters were input

        if verbose is None and self.verbose:
            print('model: ',self.niter,args)

        # Args are [amp,xcen,ycen] for all Nstars + sky offset
        # so 3*Nstars+1 parameters

        psf = self.psf

        # Figure out the parameters of ALL the stars
        #  some stars and parameters are FROZEN
        if self.nfreezepars>0 and allparams is False:
            allpars = self.pars
            allpars[self.freepars] = args
        else:
            allpars = args
        
        if allparams is False:
            dostars = np.arange(self.nstars)[self.freestars]
        else:
            dostars = np.arange(self.nstars)
        native = groupfit_cpp.assemble(self, allpars, dostars, model=True, jacobian=False)
        if native is not None:
            allim, _, usepix = native
        else:
            allim = np.zeros(self.ntotpix, float)
            usepix = np.zeros(self.ntotpix, bool)
            for i in dostars:
                pars = allpars[i*3:(i+1)*3]
                xind = self.xlist[i]
                yind = self.ylist[i]
                invindex = self.invindexlist[i]
                im1 = psf(xind,yind,pars)
                allim[invindex] += im1
                usepix[invindex] = True

        allim += allpars[-1]  # add sky offset
            
        self.usepix = usepix
        nusepix = np.sum(usepix)
        
        if trim and nusepix<self.ntotpix:            
            unused = np.arange(self.ntotpix)[~usepix]
            allim = np.delete(allim,unused)
        
        self.niter += 1
        
        return allim

    
    def jac(self,x,*args,retmodel=False,trim=False,allparams=False,verbose=None):
        """ Calculate the jacobian for the pixels and parameters we are fitting"""

        if verbose is None and self.verbose:
            print('jac: ',self.njaciter,args)

        # Args are [amp,xcen,ycen] for all Nstars + sky offset
        # so 3*Nstars+1 parameters
        
        psf = self.psf

        # Figure out the parameters of ALL the stars
        #  some stars and parameters are FROZEN
        if self.nfreezepars>0 and allparams is False:
            allpars = self.pars
            if len(args) != (len(self.pars)-self.nfreezepars):
                print('problem')
                import pdb; pdb.set_trace()
            allpars[self.freepars] = args
        else:
            allpars = args
        
        if allparams is False:
            dostars = np.arange(self.nstars)[self.freestars]
        else:
            dostars = np.arange(self.nstars)
        native = groupfit_cpp.assemble(self, allpars, dostars, model=retmodel, jacobian=True)
        if native is not None:
            im, jac, usepix = native
        else:
            jac = np.zeros((self.ntotpix, len(self.pars)), float)
            if retmodel:
                im = np.zeros(self.ntotpix, float)
            usepix = np.zeros(self.ntotpix, bool)
            for i in dostars:
                pars = allpars[i*3:(i+1)*3]
                #bbox = self.bboxdata[i]
                xind = self.xlist[i]
                yind = self.ylist[i]
                invindex = self.invindexlist[i]
                xdata = (xind,yind)
                if retmodel:
                    m,jac1 = psf.jac(xdata,*pars,retmodel=True)
                else:
                    jac1 = psf.jac(xdata,*pars)
                jac[invindex,i*3] = jac1[:,0]
                jac[invindex,i*3+1] = jac1[:,1]
                jac[invindex,i*3+2] = jac1[:,2]
                #jac[invindex,i*4+3] = jac1[:,3]
                if retmodel:
                    im[invindex] += m
                usepix[invindex] = True

        # Sky gradient
        jac[:,-1] = 1
            
        # Remove frozen columns
        if self.nfreezepars>0 and allparams is False:
            jac = np.delete(jac,np.arange(len(self.pars))[self.freezepars],axis=1)


        self.usepix = usepix
        nusepix = np.sum(usepix)

        # Trim out unused pixels
        if trim and nusepix<self.ntotpix:
            unused = np.arange(self.ntotpix)[~usepix]
            jac = np.delete(jac,unused,axis=0)
            if retmodel:
                im = np.delete(im,unused)
        
        self.njaciter += 1
        
        if retmodel:
            return im,jac
        else:
            return jac

    def linesearch(self,xdata,bestpar,dbeta,m,jac):
        # Perform line search along search gradient
        # Residuals
        flux = self.resflatten[self.usepix]-self.skyflatten[self.usepix]
        # Weights
        wt = 1/self.errflatten[self.usepix]**2

        midpoint = self.model(xdata, *(bestpar + 0.5 * dbeta), trim=True)
        end = self.model(xdata, *(bestpar + dbeta), trim=True)
        if groupfit_cpp.line_search_costs is None:
            costs = [np.sum((flux - trial)**2 * wt) for trial in (m, midpoint, end)]
        else:
            costs = groupfit_cpp.line_search_costs(flux, wt, m, midpoint, end)
        alpha = dln.quadratic_bisector(np.array([0.0, 0.5, 1.0]), np.asarray(costs))
        alpha = np.clip(alpha, 0.0, 1.0)
        if not np.isfinite(alpha):
            alpha = 1.0
        return alpha, alpha * dbeta

    def ampfit(self, trim=True):
        """Fit amplitudes at fixed positions and return one value per active star."""
        stars = np.flatnonzero(self.freestars)
        guess = self.pars[3 * stars]
        free = self.freepars[3 * stars]
        if not np.any(free):
            return guess

        native = groupfit_cpp.assemble(self, self.pars, stars, amplitude_design=True)
        shape = (self.ntotpix, len(stars))
        if native is None:
            design = np.zeros(shape, float)
            usepix = np.zeros(self.ntotpix, bool)
            for column, star in enumerate(stars):
                pars = self.pars[3 * star:3 * star + 3].copy()
                pars[0] = 1.0
                pixels = self.invindexlist[star]
                design[pixels, column] = self.psf(self.xlist[star], self.ylist[star], pars)
                usepix[pixels] = True
            design = sparse.csc_matrix(design)
        else:
            values, rows, offsets, usepix = native
            design = sparse.csc_matrix((values, rows, offsets), shape=shape)

        residual = self.resflatten - self.skyflatten - self.pars[-1]
        if trim and not np.all(usepix):
            design = design[usepix]
            residual = residual[usepix]
        residual -= design @ guess
        guess[free] += sparse.linalg.lsqr(
            design[:, free], residual, atol=1e-4, btol=1e-4
        )[0]
        return guess

    def centroid(self):
        """Estimate position updates at fixed amplitudes."""
        stars = np.flatnonzero(self.freestars)
        residual = self.resflatten - self.skyflatten - self.pars[-1]
        native = groupfit_cpp.assemble(
            self, self.pars, stars, centroid_residual=residual
        )
        if native is not None:
            return native[:, 0], native[:, 1]

        positions = self.starpars[stars, 1:].copy()
        derivatives = []
        for star in stars:
            pixels = self.invindexlist[star]
            coords = self.xlist[star], self.ylist[star]
            model, jac = self.psf.jac(coords, *self.starpars[star], retmodel=True)
            residual[pixels] -= model
            derivatives.append(jac[:, 1:3])

        for row, star in enumerate(stars):
            free = self.freepars[3 * star + 1:3 * star + 3]
            if np.any(free):
                pixels = self.invindexlist[star]
                positions[row, free] += lsq.cholesky_jac_solve(
                    derivatives[row][:, free], residual[pixels]
                )
        return positions[:, 0], positions[:, 1]

    def fit_sequential(self, bounds, maxiter, minpercdiff, reskyiter):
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

    def cov(self):
        """ Determine the covariance matrix."""

        # https://stats.stackexchange.com/questions/93316/parameter-uncertainty-after-non-linear-least-squares-estimation
        # more background here, too: http://ceres-solver.org/nnls_covariance.html        
        xdata = np.arange(self.ntotpix)
        # Hessian = J.T * T, Hessian Matrix
        #  higher order terms are assumed to be small
        # https://www8.cs.umu.se/kurser/5DA001/HT07/lectures/lsq-handouts.pdf
        mjac = self.jac(xdata,*self.pars,allparams=True,trim=False,verbose=False)
        # Weights
        #   If weighted least-squares then
        #   J.T * W * J
        #   where W = I/sig_i**2
        weights = 1 / self.errflatten**2
        hess = mjac.T @ (weights[:, None] * mjac)
        #hess = mjac.T @ mjac  # not weighted
        # cov = H-1, covariance matrix is inverse of Hessian matrix
        cov_orig = lsq.inverse(hess)
        # Rescale to get an unbiased estimate
        # cov_scaled = cov * (RSS/(m-n)), where m=number of measurements, n=number of parameters
        # RSS = residual sum of squares
        #  using rss gives values consistent with what curve_fit returns
        bestmodel = self.model(xdata,*self.pars,allparams=True,trim=False,verbose=False)
        resid = self.imflatten-self.skyflatten-bestmodel
        #cov = cov_orig * (np.sum(resid**2)/(self.ntotpix-len(self.pars)))
        # Use chi-squared, since we are doing the weighted least-squares and weighted Hessian
        chisq = np.sum(resid**2/self.errflatten**2)        
        cov = cov_orig * (chisq/(self.ntotpix-len(self.pars)))  # what MPFITFUN suggests, but very small

        # cov = lqr.jac_covariange(mjac,resid,wt)
        
        return cov

        
    
def fit(psf,image,cat,method='qr',fitradius=None,recenter=True,maxiter=10,minpercdiff=0.5,
        reskyiter=2,nofreeze=False,skyfit=True,absolute=False,verbose=False):
    """
    Fit PSF to group of stars in an image.

    Parameters
    ----------
    psf : PSF object
       PSF object with initial parameters to use.
    image : CCDData object
       Image to use to fit PSF model to stars.
    cat : table
       Catalog with initial amp/x/y values for the stars to use to fit the PSF.
    method : str, optional
       Method to use for solving the non-linear least squares problem: "cholesky",
       "qr", "svd", "sparse", "htcen", "curve_fit", or "sequential". Default is "qr".
       "sequential" updates the shared residual after each star.
    fitradius: float, optional
       The fitting radius in pixels.  By default the PSF FWHM is used.
    recenter : boolean, optional
       Allow the centroids to be fit.  Default is True.
    maxiter : int, optional
       Maximum number of iterations to allow.  Only for methods "cholesky", "qr" or "svd".
       Default is 10.
    minpercdiff : float, optional
       Minimum percent change in the parameters to allow until the solution is
       considered converged and the iteration loop is stopped.  Only for methods
       "cholesky", "qr" and "svd".  Default is 0.5.
    reskyiter : int, optional
       After how many iterations to re-calculate the sky background. Default is 2.
    absolute : boolean, optional
       Input and output coordinates are in "absolute" values using the image bounding box.
         Default is False, everything is relative.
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
    sky : numpy array
       Best-fitting sky image.

    Example
    -------

    outcat,model,sky = fit(psf,image,cat)

    """

    start = time.time()
    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging   
    
    # Check input catalog
    for n in ['x','y']:
        if n not in cat.keys():
            raise ValueError('Cat must have x and y columns')

    # Check the method
    method = str(method).lower()    
    if method not in ['cholesky','svd','qr','sparse','htcen','curve_fit','sequential']:
        raise ValueError('Only cholesky, svd, qr, sparse, htcen, curve_fit or sequential methods currently supported')

    # Make sure image is CCDData
    if isinstance(image,CCDData) is False:
        image = CCDData(image)
    
    nstars = np.array(cat).size
    
    # Image offsets
    if absolute:
        imx0 = image.bbox.xrange[0]
        imy0 = image.bbox.yrange[0]
        cat['x'] -= imx0
        cat['y'] -= imy0        
        
    # Start the Group Fitter
    gf = GroupFitter(psf,image,cat,fitradius=fitradius,verbose=(verbose>=2))
    xdata = np.arange(gf.ntotpix)
    if skyfit==False:
        gf.freezepars[-1] = True  # freeze sky value

    # Centroids fixed
    if recenter==False:
        gf.freezepars[1::3] = True  # freeze X values
        gf.freezepars[2::3] = True  # freeze Y values
        
    # Perform the fitting
    #--------------------
    
    # Initial estimates
    initpar = np.zeros(nstars*3+1,float)
    initpar[0:-1:3] = gf.staramp
    initpar[1::3] = cat['x']
    initpar[2::3] = cat['y']
    initpar[-1] = 0.0
    
    # Make bounds
    #  this requires all 3*Nstars parameters to be input
    bounds = gf.mkbounds(initpar,image.shape,xoff=2)    
        
    # Curve_fit
    #   dealt with separately
    if method == 'sequential':
        gf.fit_sequential(bounds, maxiter, minpercdiff, reskyiter)
    elif method=='curve_fit':
        # Perform the fitting
        bounds = [np.zeros(gf.nstars*3+1,float)-np.inf,
                  np.zeros(gf.nstars*3+1,float)+np.inf]
        bounds[0][0:-1:3] = 0
        if recenter:
            bounds[0][1::3] = cat['x']-2
            bounds[1][1::3] = cat['x']+2
            bounds[0][2::3] = cat['y']-2
            bounds[1][2::3] = cat['y']+2
        else:
            bounds[0][1::3] = cat['x']-1e-7
            bounds[1][1::3] = cat['x']+1e-7
            bounds[0][2::3] = cat['y']-1e-7
            bounds[1][2::3] = cat['y']+1e-7         
        bestpar,cov = curve_fit(gf.model,xdata,gf.imflatten-gf.skyflatten,bounds=bounds,
                                sigma=gf.errflatten,p0=initpar,jac=gf.jac)
        bestmodel = gf.model(xdata,*bestpar)
        perror = np.sqrt(np.diag(cov))
        chisq = np.sum((gf.imflatten-gf.skyflatten-bestmodel)**2/gf.errflatten**2)
        gf.pars = bestpar
        gf.chisq = chisq

        
    # All other fitting methods
    else:

        # Iterate
        bestpar_all = initpar.copy()        
        # centroids fixed, only keep amps
        if recenter==False:
            initpar = initpar[0::3]  # amps and sky offset
        # sky offset fixed
        if skyfit==False:
            initpar = initpar[0:-1]  # no sky offset
        gf.niter = 0
        maxpercdiff = 1e10
        bestpar = initpar.copy()
        npars = len(bestpar)
        maxsteps = gf.steps(gf.pars,bounds)  # maximum steps, requires all 3*Nstars parameters
        while (gf.niter<maxiter and maxpercdiff>minpercdiff and gf.nfreepars>0):
            start0 = time.time()

            # Evaluate the current point for either update strategy.
            m, jac = gf.jac(xdata, *bestpar, retmodel=True, trim=True)
            dy = gf.resflatten[gf.usepix] - gf.skyflatten[gf.usepix] - m
            wt = 1 / gf.errflatten[gf.usepix]**2

            if method != 'htcen':
                dbeta_free = lsq.jac_solve(jac, dy, method=method, weight=wt)
            else:
                # Estimate amplitudes first, then centroid using those amplitudes.
                # Restore the starting point before evaluating line-search trials.
                start_pars = gf.pars.copy()
                trial_pars = start_pars.copy()
                try:
                    trial_pars[0:-1:3][gf.freestars] = gf.ampfit()
                    gf.pars = trial_pars
                    if recenter:
                        newx, newy = gf.centroid()
                        trial_pars[1::3][gf.freestars] = newx
                        trial_pars[2::3][gf.freestars] = newy
                finally:
                    gf.pars = start_pars
                dbeta_free = (trial_pars - start_pars)[gf.freepars]

            dbeta_free[~np.isfinite(dbeta_free)] = 0.0
            alpha, new_dbeta_free = gf.linesearch(xdata, bestpar, dbeta_free, m, jac)
            new_dbeta = np.zeros(len(gf.pars),float)
            new_dbeta[gf.freepars] = new_dbeta_free
            
            # Update parameters
            oldpar = bestpar.copy()
            oldpar_all = bestpar_all.copy()
            #bestpar_all = gf.newpars(gf.pars,dbeta,bounds,maxsteps)
            bestpar_all = gf.newpars(gf.pars,new_dbeta,bounds,maxsteps)            
            bestpar = bestpar_all[gf.freepars]
            # Check differences and changes
            diff_all = np.abs(bestpar_all-oldpar_all)
            percdiff_all = diff_all.copy()*0
            percdiff_all[0:-1:3] = diff_all[0:-1:3]/np.maximum(oldpar_all[0:-1:3],0.0001)*100  # amp
            percdiff_all[1::3] = diff_all[1::3]*100               # x
            percdiff_all[2::3] = diff_all[2::3]*100               # y
            percdiff_all[-1] = diff_all[-1]/np.maximum(np.abs(oldpar_all[-1]),1)*100
            diff = diff_all[gf.freepars]
            percdiff = percdiff_all[gf.freepars]
            
            # Freeze parameters/stars that converged
            #  also subtract models of fixed stars
            #  also return new free parameters
            if not nofreeze:
                frzpars = percdiff<=minpercdiff
                freeparsind, = np.where(~gf.freezepars)
                bestpar = gf.freeze(bestpar,frzpars)
                # If the only free parameter is the sky offset,
                #  then freeze it as well
                if gf.nfreepars==1 and gf.freepars[-1]==True:
                    gf.freezepars[-1] = True
                    bestpar = []
                npar = len(bestpar)
                if verbose:
                    print('Nfrozen pars = '+str(gf.nfreezepars))
                    print('Nfrozen stars = '+str(gf.nfreezestars))
                    print('Nfree pars = '+str(npar))
            else:
                gf.pars = bestpar_all.copy()
            maxpercdiff = np.max(percdiff)

            # Get model and chisq
            if method != 'curve_fit':
                bestmodel = gf.model(xdata,*gf.pars,allparams=True)
                resid = gf.imflatten-gf.skyflatten-bestmodel
                chisq = np.sum(resid**2/gf.errflatten**2)
                gf.chisq = chisq
              
            if verbose:
                print('Iter = '+str(gf.niter))
                print('Pars = '+str(gf.pars))
                print('Percent diff = '+str(percdiff))
                print('Diff = '+str(diff))
                print('chisq = '+str(chisq))
                
            # Re-estimate the sky
            if gf.niter % reskyiter == 0:
                print('Re-estimating the sky')
                gf.sky()

            if verbose:
                print('iter dt =  %.2f sec' % (time.time()-start0))
                
            gf.niter += 1     # increment counter
        
    # Check that all starniter are set properly
    #  if we stopped "prematurely" then not all stars were frozen
    #  and didn't have starniter set
    gf.starniter[gf.starniter==0] = gf.niter
    
    # Make final model
    gf.unfreeze()
    model = CCDData(gf.modelim,bbox=image.bbox,unit=image.unit)
        
    # Estimate uncertainties
    if method != 'curve_fit':
        # Calculate covariance matrix
        cov = gf.cov()
        perror = np.sqrt(np.diag(cov))
        
    pars = gf.pars
    if verbose:
        print('Best-fitting parameters: '+str(pars))
        print('Errors: '+str(perror))

        
    # Put in catalog
    # Initialize catalog
    dt = np.dtype([('id',int),('amp',float),('amp_error',float),('x',float),
                   ('x_error',float),('y',float),('y_error',float),('sky',float),
                   ('flux',float),('flux_error',float),('mag',float),('mag_error',float),
                   ('rms',float),('chisq',float),('niter',int)])
    outcat = np.zeros(nstars,dtype=dt)
    if 'id' in cat.keys():
        outcat['id'] = cat['id']
    else:
        outcat['id'] = np.arange(nstars)+1
    outcat['amp'] = pars[0:-1:3]
    outcat['amp_error'] = perror[0:-1:3]
    outcat['x'] = pars[1::3]
    outcat['x_error'] = perror[1::3]
    outcat['y'] = pars[2::3]
    outcat['y_error'] = perror[2::3]
    outcat['sky'] = gf.starsky + pars[-1]
    outcat['flux'] = outcat['amp']*psf.flux()
    outcat['flux_error'] = outcat['amp_error']*psf.flux()    
    outcat['mag'] = -2.5*np.log10(np.maximum(outcat['flux'],1e-10))+25.0
    outcat['mag_error'] = (2.5/np.log(10))*outcat['flux_error']/outcat['flux']
    outcat['niter'] = gf.starniter  # what iteration it converged on
    outcat = Table(outcat)

    # Relculate chi-squared and RMS of fit
    for i in range(nstars):
        xlist = gf.xlist0[i]
        ylist = gf.ylist0[i]
        flux = image.data[ylist,xlist].copy()
        err = image.error[ylist,xlist]
        xdata = (xlist,ylist)
        if method == 'sequential':
            residual = flux - gf.skyim[ylist, xlist] - pars[-1] - model.data[ylist, xlist]
        else:
            model1 = psf(xlist,ylist,pars=[outcat['amp'][i],outcat['x'][i],outcat['y'][i]])
            residual = flux - outcat['sky'][i] - model1.ravel()
        chisq = np.mean((residual / err)**2)
        outcat['chisq'][i] = chisq
        # chi value, RMS of the residuals as a fraction of the amp
        rms = np.sqrt(np.mean((residual/outcat['amp'][i])**2))
        outcat['rms'][i] = rms
        
    # Image offsets for absolute X/Y coordinates
    if absolute:
        outcat['x'] += imx0
        outcat['y'] += imy0
        cat['x'] += imx0
        cat['y'] += imy0        

    if verbose:
        print('dt = %.2f sec' % (time.time()-start))        
        
    sky = gf.skyim + pars[-1] if method == 'sequential' else gf.skyim
    return outcat,model,sky
