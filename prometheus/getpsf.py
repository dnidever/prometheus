#!/usr/bin/env python

"""GETPSF.PY - Determine the PSF by fitting to multiple stars in an image

"""

__authors__ = 'David Nidever <dnidever@montana.edu?'
__version__ = '20210430'  # yyyymmdd


import os
import sys
import numpy as np
import warnings
from astropy.io import fits
from astropy.stats import mad_std
from astropy.table import Table
import astropy.units as u
from scipy.optimize import curve_fit, least_squares, line_search
from scipy.interpolate import interp1d,interp2d
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import map_coordinates
#from astropy.nddata import CCDData,StdDevUncertainty
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
import copy
import logging
import time
from . import leastsquares as lsq,models,utils
from . import groupfit_cpp
from .ccddata import CCDData

# Fit a PSF model to multiple stars in an image

try:
    from ._models_cpp import profile_psf_stars
except ImportError:
    profile_psf_stars = None


try:
    from ._models_cpp import collapse_psf_stack
except ImportError:
    collapse_psf_stack = None


def _native_psf_type(psf):
    if profile_psf_stars is None or psf.haslookup:
        return None
    return groupfit_cpp._psf_types().get(type(psf))


def starcube(cat,image,npix=51,fillvalue=np.nan,*,mask_aware=False,aligned_radius=None):
    """
    Produce a cube of cutouts of stars.

    Parameters
    ----------
    cat : table
       The catalog of stars to use.  This should have "x" and "y" columns and
         preferably also "amp".
    image : CCDData object
       The image to use to generate the stellar images.
    fillvalue : float, optional
       The fill value to use for pixels that are bad are off the image.
            Default is np.nan.
    mask_aware : bool, optional
       Exclude masked and nonfinite input pixels from the aligned stamp.
    aligned_radius : int, optional
       Limit output coordinates to this distance along each axis, preserving
       the original stamp and interpolation on the input side.

    Returns
    -------
    cube : numpy array
       Two-dimensional cube (Npix,Npix,Nstars) of the star images.

    Example
    -------

    cube = starcube(cat,image)

    """

    # Get the residuals data
    nstars = len(cat)
    nhpix = npix//2
    offsets = np.arange(npix) - nhpix
    if aligned_radius is not None:
        if aligned_radius < 0:
            raise ValueError("Aligned radius cannot be negative")
        offsets = offsets[np.abs(offsets) <= aligned_radius]
    cube = np.full((offsets.size, offsets.size, nstars), fillvalue, dtype=float)
    grid = None
    for i in range(nstars):
        xcen = cat['x'][i]            
        ycen = cat['y'][i]
        bbox = models.starbbox((xcen,ycen),image.shape,nhpix)
        flux = image.data[bbox.slices]-image.sky[bbox.slices]
        if mask_aware:
            valid = np.isfinite(flux)
            if image.mask is not None:
                valid &= ~np.asarray(image.mask[bbox.slices], dtype=bool)
            if not np.any(valid):
                continue
        if 'amp' in cat.columns:
            amp = cat['amp'][i]
        elif 'peak' in cat.columns:
            amp = cat['peak'][i]
        elif mask_aware:
            amp = np.max(flux[valid])
        else:
            amp = flux[int(np.round(ycen)),int(np.round(xcen))]
        if mask_aware:
            if not np.isfinite(amp) or amp <= 0:
                amp = np.max(flux[valid])
            if not np.isfinite(amp) or amp <= 0:
                continue
            if not np.all(valid) or min(flux.shape) < 4:
                if grid is None:
                    grid = np.array(np.meshgrid(offsets, offsets, indexing="ij"))
                pixels = grid + np.array([ycen - bbox.iymin, xcen - bbox.ixmin])[:, None, None]
                # Require every contributing bilinear pixel to be valid.
                coverage = map_coordinates(valid.astype(float), pixels, order=1, prefilter=False)
                aligned = map_coordinates(
                    np.where(valid, flux / amp, 0.0), pixels, order=1, prefilter=False,
                )
                cube[:,:,i] = np.where(coverage >= 1 - 1e-12, aligned, fillvalue)
                continue
            input_x = np.arange(bbox.ixmin, bbox.ixmax)
            input_y = np.arange(bbox.iymin, bbox.iymax)
        else:
            im = image[bbox.slices]
            input_x, input_y = im.x, im.y
        f = RectBivariateSpline(input_y.astype(float) - ycen,
                                input_x.astype(float) - xcen, flux / amp)
        xcover = (offsets >= bbox.ixmin - xcen) & (offsets <= bbox.ixmax - 1 - xcen)
        ycover = (offsets >= bbox.iymin - ycen) & (offsets <= bbox.iymax - 1 - ycen)
        cube[:,:,i][np.ix_(ycover, xcover)] = f(offsets[ycover], offsets[xcover], grid=True)
    return cube

def _lookup_basis(u, v, size):
    ix = np.clip(np.floor(u).astype(int), 0, size - 2)
    iy = np.clip(np.floor(v).astype(int), 0, size - 2)
    du, dv = u - ix, v - iy
    origin = iy * size + ix
    nodes = np.column_stack((origin, origin + 1, origin + size, origin + size + 1))
    basis = np.column_stack(((1 - du)*(1 - dv), du*(1 - dv), (1 - du)*dv, du*dv))
    return nodes, basis


def _detector_lookup(psf, image, stars, *, core=None):
    """Fit a constant bilinear lookup directly to unmasked detector pixels."""
    size = psf.npix
    radius = psf.radius
    fine_size = 0
    if core is not None:
        full = core * psf.fwhm()
        outer = min(radius, full + .5 * psf.fwhm())
        if not 0 < full < outer:
            raise ValueError('Fine lookup core must leave room for a taper inside the PSF footprint')
        fine_size = 2 * int(np.ceil(2 * outer)) + 1
    columns, values, residuals = [], [], []
    sky, error = image.sky, image.error
    for star in stars:
        amp, xc, yc = (float(star[key]) for key in ('amp', 'x', 'y'))
        if not np.all(np.isfinite((amp, xc, yc))) or amp <= 0:
            continue
        box = psf.starbbox((xc, yc), image.shape, radius)
        x, y = psf.bbox2xy(box)
        data = image.data[box.slices] - sky[box.slices]
        err = error[box.slices]
        dx, dy = x - xc, y - yc
        good = ((dx**2 + dy**2 <= radius**2) & np.isfinite(data)
                & np.isfinite(err) & (err > 0))
        if image.mask is not None:
            good &= ~image.mask[box.slices]
        if not np.any(good):
            continue
        x, y, err = x[good], y[good], err[good]
        data = data[good]
        dx, dy = dx[good], dy[good]
        nodes, basis = _lookup_basis(dx + size//2, dy + size//2, size)
        if fine_size:
            center = fine_size // 2
            fine_x = np.clip(2.*dx + center, 0, fine_size - 1)
            fine_y = np.clip(2.*dy + center, 0, fine_size - 1)
            fine_nodes, fine_basis = _lookup_basis(fine_x, fine_y, fine_size)
            fine_basis *= models.lookup_core_weight(np.hypot(dx, dy), full, outer)[:, None]
            nodes = np.column_stack((nodes, fine_nodes + size**2))
            basis = np.column_stack((basis, fine_basis))
        columns.append(nodes)
        values.append(basis * (amp / err)[:, None])
        residuals.append((data - psf(x, y, pars=[amp, xc, yc], nolookup=True)) / err)

    if not residuals:
        return None
    residual = np.concatenate(residuals)
    rows = np.repeat(np.arange(len(residual)), 8 if fine_size else 4)
    design = coo_matrix((np.concatenate(values).ravel(), (rows, np.concatenate(columns).ravel())),
                        shape=(len(residual), size**2 + fine_size**2)).tocsr()
    # Normalize columns for the sparse solve. Damping keeps poorly sampled
    # combinations of table entries from undoing each other at large amplitude.
    power = np.asarray(design.power(2).sum(axis=0)).ravel()
    measured = power > 0
    floor = np.median(power[measured]) * 0.01
    scale = np.zeros_like(power)
    scale[measured] = 1 / np.sqrt(np.maximum(power[measured], floor))
    if fine_size:
        scale[size**2:] *= .5
    design = design.multiply(scale).tocsr()
    weight = np.ones(len(residual))
    for _ in range(3):
        correction = lsqr(design.multiply(weight[:, None]).tocsr(), residual * weight,
                          damp=0.03, atol=1e-6, btol=1e-6, iter_lim=100)[0]
        discrepancy = np.abs(residual - design @ correction)
        weight = np.sqrt(3.0 / np.maximum(discrepancy, 3.0))
    correction *= scale
    coarse = correction[:size**2].reshape(size, size)
    if fine_size:
        return models.CoreLookup(coarse, correction[size**2:].reshape(fine_size, fine_size),
                                 full, outer)
    return coarse


def mkempirical(cube,order=0,coords=None,shape=None,rect=False,lookup=False):
    """
    Take a star cube and collapse it to make an empirical PSF using median
    and outlier rejection.

    Parameters
    ----------
    cube : numpy array
      Three-dimensional cube of star images (or residual images) of shape
        (Npix,Npix,Nstars).
    order : int, optional
      The order of the variations. 0-constant, 1-linear terms.  If order=1,
        Then coords and shape must be input.
    coords : tuple, optional
      Two-element tuple of the X/Y coordinates of the stars.  This is needed
        to generate the linear empirical model (order=1).
    shape : tuple, optional
      Two-element tuple giving the shape (Ny,Nx) of the image.  This is
        needed to generate the linear empirical model (order=1).
    rect : boolean, optional
      Return a list of RectBivariateSpline functions rather than a numpy array.
    lookup : boolean, optional
      Parameter to indicate if this is a lookup table.  If lookup=False, then
      the constant term is constrained to be non-negative. Default is False.

    Returns
    -------
    epsf : numpy array
      The empirical PSF model  If order=0, then this is just a 2D image.  If
        order=1, then it will be a 3D cube (Npix,Npix,4) where the four terms
        are [constant, X-term, Y-term, X*Y-term].  If rect=True, then a list
        of RectBivariateSpline functions are returned.

    Example
    -------

    epsf = mkempirical(cube,order=0)

    or

    epsf = mkempirical(cube,order=1,coords=coords,shape=im.shape)

    """

    ny,nx,nstar = cube.shape
    npix = ny
    nhpix = ny//2
    
    if order == 0 and collapse_psf_stack is not None and nstar:
        medim, nbadstar, rms = collapse_psf_stack(cube, False)
    else:
        # Do outlier rejection in each pixel
        med = np.nanmedian(cube,axis=2)
        bad = ~np.isfinite(med)
        if np.sum(bad)>0:
            med[bad] = np.nanmedian(med)
        sig = mad_std(cube, axis=2, ignore_nan=True)
        bad = ~np.isfinite(sig)
        if np.sum(bad)>0:
            sig[bad] = np.nanmedian(sig)
        # Mask outlier points
        outliers = ((np.abs(cube-med.reshape((med.shape)+(-1,)))>3*sig.reshape((med.shape)+(-1,)))
                    & np.isfinite(cube))
        nbadstar = np.sum(outliers,axis=(0,1))
        difference = np.abs(cube - med[:, :, None])
        limit = 3 * sig[:, :, None]
        goodmask = (difference <= limit if order == 0 else difference < limit) & np.isfinite(cube)
        # Now take the mean of the unmasked pixels
        macube = np.ma.array(cube,mask=~goodmask)
        medim = macube.mean(axis=2)
        medim = medim.data
    
        # Check how well each star fits the median
        goodpix = macube.count(axis=(0,1))
        rms = np.sqrt(np.nansum((cube-medim.reshape((medim.shape)+(-1,)))**2,axis=(0,1))/goodpix)

    xx,yy = np.meshgrid(np.arange(npix)-nhpix,np.arange(npix)-nhpix)
    rr = np.sqrt(xx**2+yy**2)        
    x = xx[0,:]
    y = yy[:,0]
    mask = (rr<=nhpix)
    
    # Constant
    if order==0:
        # Make sure it goes to zero at large radius
        medim *= mask  # mask corners
        # Make sure values are positive
        if lookup==False:
            medim = np.maximum(medim,0.0)
        if rect:
            fpars = [RectBivariateSpline(y,x,medim)]
        else:
            fpars = medim
            
    # Linear
    elif order==1:
        if coords is None or shape is None:
            raise ValueError('Need coords and shape with order=1')
        pars = np.zeros((ny,nx,4),float)
        # scale coordinates to -1 to +1
        xcen,ycen = coords
        relx,rely = models.relcoord(xcen,ycen,shape)
        # Loop over pixels and fit line to x/y
        for i in range(ny):
            for j in range(nx):
                data1 = cube[i,j,:]
                if np.sum(np.abs(data1)) != 0:
                    # maybe use a small maxiter
                    pars1,perror1 = utils.poly2dfit(relx,rely,data1)
                    pars[i,j,:] = pars1
        # Make sure it goes to zero at large radius
        if rect:
            fpars = []
            for i in range(4):
                # Make sure edges are zero on average for higher-order terms
                outer = np.median(pars[rr>nhpix*0.8,i])
                pars[:,:,i] -= outer
                # Mask corners
                pars[:,:,i] *= mask
                # Each higher-order term must have ZERO total volume
                # Set up the spline function that we can use to do
                # the interpolation
                fpars.append(RectBivariateSpline(y,x,pars[:,:,i]))
        else:
            fpars = pars
                
    return fpars,nbadstar,rms

def findpsfnei(allcat,psfcat,npix):
    """
    Find stars near PSF stars.

    Parameters
    ----------
    allcat : table
      Catalog of all sources in the image.
    psfcat : table
      Catalog of PSF stars.
    npix : int
      Search radius in pixels.

    Returns
    -------
    indall : numpy array
       List of indices into allcat that are neighbors to
        the PSF stars (within radius of npix), and are not
        PSF stars themselves.

    Example
    -------

    indall = findpsfnei(allcat,psfcat,npix)

    """
    # Returns distance and index of closest neighbor
    
    nallcat = len(allcat)
    npsfcat = len(psfcat)
    
    # Use KD-tree
    X1 = np.vstack((allcat['x'].data,allcat['y'].data)).T
    X2 = np.vstack((psfcat['x'].data,psfcat['y'].data)).T
    kdt = cKDTree(X1)
    # Get distance for 2 closest neighbors
    dist, ind = kdt.query(X2, k=50, distance_upper_bound=np.sqrt(2)*npix//2)
    # closest neighbor is always itself, remove it 
    dist = dist[:,1:]
    ind = ind[:,1:]
    # Add up all the stars
    gdall, = np.where(np.isfinite(dist.ravel()))
    indall = ind.ravel()[gdall]
    # Get unique ones
    indall = np.unique(indall)

    # Make sure none of them are our psf stars
    from dlnpyutils import coords

    ind1,ind2,dist = coords.xmatch(allcat['x'][indall],allcat['y'][indall],psfcat['x'],psfcat['y'],5)
    # Remove any matches
    if len(ind1)>0:
        indall = np.delete(indall,ind1)
    
    return indall

def subtractnei(image,allcat,psfcat,psf):
    """
    Subtract neighboring stars to PSF stars from the image.

    Parameters
    ----------
    image : CCDDdata object
       The input image from which to subtract PSF neighbor stars.
    allcat : table
      Catalog of all sources in the image.
    psfcat : table
      Catalog of PSF stars.
    psf : PSF object
      The PSF model.

    Returns
    -------
    resid : CCDData object
      The input images with the PSF neighbor stars subtracted.

    Example
    -------

    subim = subtractnei(image,allcat,psfcat,psf)

    """

    indnei = findpsfnei(allcat,psfcat,psf.npix)
    nnei = len(indnei)

    flux = image.data-image.sky
    resid = image.copy()
    fitradius = psf.fwhm()*0.5
    
    # Loop over neighboring stars and fit just the core
    for i in range(nnei):
        x1 = allcat['x'][indnei[i]]
        xp1 = int(np.minimum(np.maximum(np.round(x1),0),image.shape[1]-1))
        y1 = allcat['y'][indnei[i]]
        yp1 = int(np.minimum(np.maximum(np.round(y1),0),image.shape[0]-1))
        if 'amp' in allcat.columns:
            h1 = allcat['amp'][indnei[i]]
        elif 'peak' in allcat.columns:
            h1 = allcat['peak'][indnei[i]]
        else:
            h1 = flux[yp1,xp1]
        initpars = [h1,x1,y1] #image.sky[yp1,xp1]]
        bbox = psf.starbbox((initpars[1],initpars[2]),image.shape,psf.radius)
        # Fit amp empirically with central pixels
        flux1 = flux[bbox.slices]
        err1 = image[bbox.slices].error
        model1 = psf(pars=initpars,bbox=bbox)
        good = ((flux1/err1>2) & (flux1>0) & (model1/np.max(model1)>0.25))
        amp = np.median(flux1[good]/model1[good]) * initpars[0]
        pars = [amp, x1, y1]
        #starcat,perror = psf.fit(flux,pars=initpars,radius=fitradius,recenter=False,niter=2)
        #pars = [starcat['amp'][0],starcat['x'][0],starcat['y'][0]]
        im1 = psf(pars=pars,bbox=bbox)
        resid[bbox.slices].data -= im1
    return resid

class PSFFitter(object):

    def __init__(self,psf,image,cat,fitradius=None,verbose=False,valid_only=False):
        self.verbose = verbose
        self.psf = psf
        self.image = image
        self.cat = cat
        self.nstars = np.size(cat)
        self.niter = 0
        self.npsfpix = psf.npix
        ny,nx = image.data.shape
        self.nx = nx
        self.ny = ny
        if fitradius is None:
            if type(psf)==models.PSFPenny:
                fitradius = psf.fwhm()*1.5
            else:
                fitradius = psf.fwhm()
        self.fitradius = fitradius
        self.nfitpix = int(np.ceil(fitradius))  # +/- nfitpix
        self.staramp = np.zeros(self.nstars,float)
        if 'amp' in cat.colnames:
            self.staramp[:] = cat['amp'].copy()
        else:
            # estimate amp from flux and fwhm
            # area under 2D Gaussian is 2*pi*A*sigx*sigy
            amp = cat['flux']/(2*np.pi*(cat['fwhm']/2.35)**2)
            self.staramp[:] = np.maximum(amp,0)   # make sure it's positive
        # Original X/Y values
        self.starxcenorig = np.zeros(self.nstars,float)
        self.starxcenorig[:] = cat['x'].copy()
        self.starycenorig = np.zeros(self.nstars,float)
        self.starycenorig[:] = cat['y'].copy()
        # current best-fit values
        self.starxcen = np.zeros(self.nstars,float)
        self.starxcen[:] = cat['x'].copy()
        self.starycen = np.zeros(self.nstars,float)
        self.starycen[:] = cat['y'].copy()        
        self.starchisq = np.zeros(self.nstars,float)
        self.starrms = np.zeros(self.nstars,float)        
        self.starnpix = np.zeros(self.nstars,int)
        
        # Get xdata, ydata, error
        imdata = []
        bboxdata = []
        npixdata = []
        xlist = []
        ylist = []
        pixstart = []
        imflatten = np.zeros(self.nstars*(2*self.nfitpix+1)**2,float)
        errflatten = np.zeros(self.nstars*(2*self.nfitpix+1)**2,float)
        count = 0
        for i in range(self.nstars):
            xcen = self.starxcen[i]
            ycen = self.starycen[i]
            bbox = psf.starbbox((xcen,ycen),image.shape,radius=self.nfitpix)
            im = image[bbox.slices]
            flux = image.data[bbox.slices]-image.sky[bbox.slices]
            err = image.error[bbox.slices]
            imdata.append(im)
            bboxdata.append(bbox)
            # Trim to only the pixels that we want to fit
            #flux = im.data.copy()-im.sky.copy()
            #err = im.error.copy()
            # Zero-out anything beyond the fitting radius
            x,y = psf.bbox2xy(bbox)
            rr = np.sqrt( (x-xcen)**2 + (y-ycen)**2 )
            # Use image mask
            #  mask=True for bad values
            if image.mask is not None:           
                gdmask = (rr<=self.fitradius) & (image.mask[y,x]==False)
            else:
                gdmask = rr<=self.fitradius                
            if valid_only:
                gdmask &= np.isfinite(flux) & np.isfinite(err) & (err > 0)
            x = x[gdmask]  # raveled
            y = y[gdmask]
            flux = flux[gdmask]
            err = err[gdmask]
            npix = len(flux)
            self.starnpix[i] = npix
            imflatten[count:count+npix] = flux
            errflatten[count:count+npix] = err
            pixstart.append(count)
            xlist.append(x)
            ylist.append(y)
            npixdata.append(npix)
            count += npix

        self.imdata = imdata
        self.bboxdata = bboxdata            
        imflatten = imflatten[0:count]    # remove extra elements
        errflatten = errflatten[0:count]
        self.imflatten = imflatten
        self.errflatten = errflatten
        self.ntotpix = count
        self.xlist = xlist
        self.ylist = ylist
        self.npix = npixdata
        self.pixstart = pixstart

        
    def model(self,x,*args,refit=True,verbose=False):
        """ model function."""
        # input the model parameters
        
        if self.verbose:
            print('model: '+str(self.niter)+' '+str(args))
        
        psf = self.psf.copy()
        if type(psf)!=models.PSFEmpirical:
            psf._params = list(args)

        # Limit the parameters to the boundaries
        if type(psf)!=models.PSFEmpirical:
            lbnds,ubnds = psf.bounds
            for i in range(len(psf.params)):
                psf._params[i] = np.minimum(np.maximum(args[i],lbnds[i]),ubnds[i])
                
        # Loop over the stars and generate the model image
        allim = np.zeros(self.ntotpix,float)
        pixcnt = 0
        for i in range(self.nstars):
            image = self.imdata[i]
            amp = self.staramp[i]
            xcenorig = self.starxcenorig[i]   
            ycenorig = self.starycenorig[i]
            xcen = self.starxcen[i]   
            ycen = self.starycen[i]            
            bbox = self.bboxdata[i]
            x = self.xlist[i]
            y = self.ylist[i]
            pixstart = self.pixstart[i]
            npix = self.npix[i]
            flux = self.imflatten[pixstart:pixstart+npix]
            err = self.errflatten[pixstart:pixstart+npix]
            
            #xy = self.xydata[i]
            #x = np.arange(xy[0][0],xy[0][1]+1).astype(float)
            #y = np.arange(xy[1][0],xy[1][1]+1).astype(float)
            #rr = np.sqrt( (x-xcen).reshape(-1,1)**2 + (y-ycen).reshape(1,-1)**2 )
            #mask = rr>self.fitradius

            x0orig = xcenorig - bbox.ixmin
            y0orig = ycenorig - bbox.iymin
            x0 = xcen - bbox.ixmin
            y0 = ycen - bbox.iymin            
            
            # Fit amp/xcen/ycen if niter=1
            if refit:
                #if (self.niter<=1): # or self.niter%3==0):
                if self.niter>-1:
                    # force the positions to stay within +/-2 pixels of the original values
                    bounds = (np.array([0,np.maximum(x0orig-2,0),np.maximum(y0orig-2,0),-np.inf]),
                              np.array([np.inf,np.minimum(x0orig+2,bbox.shape[1]-1),np.minimum(y0orig+2,bbox.shape[0]-1),np.inf]))
                    # the image still has sky in it, use sky (nosky=False)
                    if np.isfinite(psf.fwhm())==False:
                        raise ValueError('PSF FWHM is not finite for parameters '+str(psf.params))
                    pars,perror,model = psf.fit(image,[amp,x0,y0],nosky=False,retpararray=True,niter=5,bounds=bounds)
                    xcen += (pars[1]-x0)
                    ycen += (pars[2]-y0)
                    amp = pars[0]                    
                    self.staramp[i] = amp
                    self.starxcen[i] = xcen
                    self.starycen[i] = ycen
                    model = psf(x,y,pars=[amp,xcen,ycen])
                    if verbose:
                        print('Star '+str(i)+' Refitting all parameters')
                        print(str([amp,xcen,ycen]))

                    #pars2,model2,mpars2 = psf.fit(image,[amp,x0,y0],nosky=False,niter=5,allpars=True)
                    #import pdb; pdb.set_trace()
                        
                # Only fit amp if niter>1
                #   do it empirically
                else:
                    #im1 = psf(pars=[1.0,xcen,ycen],bbox=bbox)
                    #wt = 1/image.error**2
                    #amp = np.median(image.data[mask]/im1[mask])                
                    model1 = psf(x,y,pars=[1.0,xcen,ycen])
                    wt = 1/err**2
                    amp = np.median(flux/model1)
                    #amp = np.median(wt*flux/model1)/np.median(wt)


                    #count = 0
                    #percdiff = 1e30
                    #while (count<3 and percdiff>0.1):                  
                    #    m,jac = psf.jac(np.vstack((x,y)),*[amp,xcen,ycen],retmodel=True)
                    #    jac = np.delete(jac,[1,2],axis=1)
                    #    dy = flux-m
                    #    dbeta = lsq.jac_solve(jac,dy,method='cholesky',weight=wt)
                    #    print(count,amp,dbeta)
                    #    amp += dbeta
                    #    percdiff = np.abs(dbeta)/np.abs(amp)*100
                    #    count += 1
                        
                    #pars2,perror2,model2 = psf.fit(image,[amp,x0,y0],nosky=False,retpararray=True,niter=5)
                    #amp = pars2[0]
                    #model = psf(x,y,pars=[amp,xcen,ycen])
                    
                    self.staramp[i] = amp
                    model = model1*amp
                    #self.starxcen[i] = pars2[1]+xy[0][0]
                    #self.starycen[i] = pars2[2]+xy[1][0]       
                    #print(count,self.starxcen[i],self.starycen[i])
                    # updating the X/Y values after the first iteration
                    #  causes problems.  bounces around too much

                    if verbose:
                        print('Star '+str(i)+' Refitting amp empirically')
                        print(str(amp))
                        
                    #if i==1: print(amp)
                    #if self.niter==2:
                    #    import pdb; pdb.set_trace()

            # No refit of stellar parameters
            else:
                model = psf(x,y,pars=[amp,xcen,ycen])

            #if self.niter>1:
            #    import pdb; pdb.set_trace()
                
            # Relculate reduced chi squared
            chisq = np.sum((flux-model.ravel())**2/err**2)/npix
            self.starchisq[i] = chisq
            # chi value, RMS of the residuals as a fraction of the amp
            rms = np.sqrt(np.mean(((flux-model.ravel())/self.staramp[i])**2))
            self.starrms[i] = rms
            
            #model = psf(x,y,pars=[amp,xcen,ycen])
            # Zero-out anything beyond the fitting radius
            #im[mask] = 0.0
            #npix = im.size
            #npix = len(x)
            allim[pixcnt:pixcnt+npix] = model.flatten()
            pixcnt += npix

            #import pdb; pdb.set_trace()
            
        self.niter += 1
            
        return allim

    
    def jac(self,x,*args,retmodel=False,refit=True):
        """ jacobian."""
        # input the model parameters

        if self.verbose:
            print('jac: '+str(self.niter)+' '+str(args))
        
        psf = self.psf.copy()
        psf._params = list(args)
        # Loop over the stars and generate the derivatives
        #-------------------------------------------------

        # Initalize output arrays
        allderiv = np.zeros((self.ntotpix,len(psf.params)),float)
        if retmodel:
            allim = np.zeros(self.ntotpix,float)
        pixcnt = 0

        # Need to run model() to calculate amp/xcen/ycen for first couple iterations
        #if self.niter<=1 and refit:
        #    dum = self.model(x,*args,refit=refit)
        dum = self.model(x,*args,refit=True) #,verbose=True)            
            
        for i in range(self.nstars):
            amp = self.staramp[i]
            xcen = self.starxcen[i]            
            ycen = self.starycen[i]
            bbox = self.bboxdata[i]
            x = self.xlist[i]
            y = self.ylist[i]
            pixstart = self.pixstart[i]
            npix = self.npix[i]
            flux = self.imflatten[pixstart:pixstart+npix]
            err = self.errflatten[pixstart:pixstart+npix]
            xdata = np.vstack((x,y))
            
            #xy = self.xydata[i]
            #x2,y2 = psf.bbox2xy(bbox)
            #xdata = np.vstack((x2.ravel(),y2.ravel()))

            #x0 = xcen - bbox.ixmin
            #y0 = ycen - bbox.iymin

            #import pdb; pdb.set_trace()
            
            # Get the model and derivative
            allpars = np.concatenate((np.array([amp,xcen,ycen]),np.array(args)))
            m,deriv = psf.jac(xdata,*allpars,allpars=True,retmodel=True)
            #if retmodel:
            #    m,deriv = psf.jac(xdata,*allpars,allpars=True,retmodel=True)
            #else:
            #    deriv = psf.jac(xdata,*allpars,allpars=True)                
            deriv = np.delete(deriv,[0,1,2],axis=1)  # remove stellar ht/xc/yc columns

            # Solve for the best amp, and then scale the derivatives (all scale with amp)
            #if self.niter>1 and refit:
            #    newamp = amp*np.median(flux/m)
            #    self.staramp[i] = newamp
            #    m *= (newamp/amp)
            #    deriv *= (newamp/amp)

            #if i==1: print(amp,newamp)
            #import pdb; pdb.set_trace()

            npix,dum = deriv.shape
            allderiv[pixcnt:pixcnt+npix,:] = deriv
            if retmodel:
                allim[pixcnt:pixcnt+npix] = m
            pixcnt += npix
            
        if retmodel:
            return allim,allderiv
        else:
            return allderiv

    def linesearch(self,xdata,bestpar,dbeta,m,jac):
        # Perform line search along search gradient
        flux = self.imflatten
        # Weights
        wt = 1/self.errflatten**2
        
        start_point = bestpar
        search_gradient = dbeta
        def obj_func(pp,m=None):
            """ chisq given the parameters."""
            if m is None:
                m = self.model(xdata,*pp)                        
            chisq = np.sum((flux.ravel()-m.ravel())**2 * wt.ravel())
            #print('obj_func: pp=',pp)
            #print('obj_func: chisq=',chisq)
            return chisq
        def obj_grad(pp,m=None,jac=None):
            """ Gradient of chisq wrt the parameters."""
            if m is None or jac is None:
                m,jac = self.jac(xdata,*pp,retmodel=True)
            # d chisq / d parj = np.sum( 2*jac_ij*(m_i-d_i))/sig_i**2)
            dchisq = np.sum( 2*jac * (m.ravel()-flux.ravel()).reshape(-1,1)
                             * wt.ravel().reshape(-1,1),axis=0)
            #print('obj_grad: pp=',pp)
            #print('obj_grad: dchisq=',dchisq)            
            return dchisq

        # Inside model() the parameters are limited to the PSF bounds()
        f0 = obj_func(start_point,m=m)
        # Do our own line search with three points and a quadratic fit.
        # Trial shapes may leave the model's valid domain (for example a
        # Moffat beta <= 1); halve the search vector until both are valid.
        def trial(scale):
            try:
                value = obj_func(start_point+scale*search_gradient)
            except ValueError:
                return np.inf
            return value if np.isfinite(value) else np.inf
        scale = 1.0
        f1, f2 = trial(0.5), trial(1.0)
        while not (np.isfinite(f1) and np.isfinite(f2)) and scale > 1/64:
            scale *= 0.5
            f1, f2 = trial(0.5*scale), trial(scale)
        if not (np.isfinite(f1) and np.isfinite(f2)):
            return 0.0, np.zeros_like(search_gradient)
        search_gradient = scale*search_gradient
        alpha = utils.quadratic_bisector(np.array([0.0,0.5,1.0]),np.array([f0,f1,f2]))
        if ~np.isfinite(alpha):
            alpha = 1.0
        alpha = np.minimum(np.maximum(alpha,0.0),1.0)  # 0<alpha<1
        # Use scipy.optimize.line_search()
        #grad0 = obj_grad(start_point,m=m,jac=jac)        
        #alpha,fc,gc,new_fval,old_fval,new_slope = line_search(obj_func, obj_grad, start_point, search_gradient, grad0,f0,maxiter=3)
        #if alpha is None:  # did not converge
        #    alpha = 1.0
        pars_new = start_point + alpha * search_gradient
        new_dbeta = alpha * search_gradient
        return alpha,new_dbeta

    def mklookup(self,order=0,korder=1,*, detector=True, core=None):
        """ Make an empirical look-up table for the residuals."""

        table = None
        if detector and order == 0 and korder == 1:
            table = _detector_lookup(self.psf, self.image, self.cat, core=core)
        if isinstance(table, models.CoreLookup):
            self.psf.lookup = table
            return
        if table is None:
            cube = starcube(self.cat, self.image, npix=self.psf.npix, mask_aware=True)
            axis = np.arange(self.psf.npix) - self.psf.npix // 2
            xx, yy = np.meshgrid(axis, axis)
            cube -= self.psf(xx, yy, pars=[1., 0., 0.], nolookup=True)[:, :, None]
            coords = (self.cat['x'].data, self.cat['y'].data)
            table, _, _ = mkempirical(cube, order=order, coords=coords,
                                     shape=self.image.shape, lookup=True)
        self.psf.lookup = models.PSFEmpirical(table, imshape=self.image.shape, order=order,
                                              lookup=True, korder=korder)

    def starmodel(self,star=None,pars=None):
        """ Generate 2D star model images that can be compared to the original cutouts.
             if star=None, then it will return all of them as a list."""

        psf = self.psf.copy()
        if pars is not None:
            psf._params = pars
        
        model = []
        if star is None:
            star = np.arange(self.nstars)
        else:
            star = [star]

        for i in star:
            image = self.imdata[i]
            amp = self.staramp[i]
            xcen = self.starxcen[i]   
            ycen = self.starycen[i]
            bbox = self.bboxdata[i]
            model1 = psf(pars=[amp,xcen,ycen],bbox=bbox)
            model.append(model1)
        return model

    
def _fit_robust_shape(fitter, psf_type, maxiter, minpercdiff):
    """Optimize shared shape while profiling stellar parameters in C++."""
    psf = fitter.psf
    usable = fitter.starnpix > 4
    good_pixels = np.repeat(usable, fitter.starnpix)
    dof = np.count_nonzero(good_pixels) - 4 * np.count_nonzero(usable) - len(psf.params)
    if dof <= 0:
        raise ValueError("Too few usable pixels to fit a shared PSF")
    x, y = np.concatenate(fitter.xlist), np.concatenate(fitter.ylist)
    offsets = np.append(fitter.pixstart, fitter.ntotpix)
    seeds = np.column_stack((fitter.staramp, fitter.starxcen, fitter.starycen))
    if not np.all(np.isfinite(seeds)):
        raise ValueError("PSF star amplitudes and positions must be finite")
    clip = 3.0
    lower, upper = (np.array(bound, dtype=float, copy=True) for bound in psf.bounds)
    lower[:2] = np.maximum(lower[:2], 1e-6)
    if psf_type == 2:
        lower[3] = max(lower[3], 1.000001)
    if psf_type == 5:
        lower[2] = max(lower[2], 1e-6)

    last_shape = None
    last_profile = None

    def profile(shape):
        nonlocal last_shape, last_profile
        if not np.array_equal(shape, last_shape):
            last_profile = profile_psf_stars(
                x, y, fitter.imflatten, fitter.errflatten, offsets, seeds,
                psf_type, shape, psf.radius, 4 if psf.binned is True else 1, clip,
                derivatives=True,
            )
            last_shape = shape.copy()
        return last_profile

    def residual(shape):
        return profile(shape)[0][good_pixels]

    def jacobian(shape):
        return profile(shape)[2][good_pixels]

    result = least_squares(
        residual, np.clip(psf.params, lower, upper), jac=jacobian,
        bounds=(lower, upper), loss="huber", f_scale=clip, max_nfev=3*maxiter,
        xtol=min(1e-4, max(minpercdiff / 100, 1e-8)),
    )
    z, fit, _ = profile(result.x)
    fitter.staramp[:], fitter.starxcen[:], fitter.starycen[:] = fit[:, :3].T
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        if end - start > 4:
            r = z[start:end]
            fitter.starchisq[i] = np.mean(r**2)
            fitter.starrms[i] = np.sqrt(np.mean((r*fitter.errflatten[start:end])**2)) / fit[i, 0]
        else:
            fitter.starchisq[i] = fitter.starrms[i] = np.inf
    inverse = np.linalg.pinv(result.jac)
    scale = np.sum(np.minimum(z[good_pixels]**2, clip**2)) / dof
    errors = np.sqrt(np.sum(inverse**2, axis=1) * scale)
    return result.x, errors


def _bounded_penny(psf, fitradius):
    """Limit the wing scale to the radius supported by the fitted pixels."""
    if type(psf) is not models.PSFPenny:
        return psf
    lower, upper = (np.array(bound, dtype=float, copy=True) for bound in psf.bounds)
    upper[4] = min(upper[4], fitradius, psf.radius)
    if not upper[4] > lower[4]:
        raise ValueError('PSF fitting radius is too small for the Penny wing')
    bounded = psf.copy()
    bounded._bounds = (lower, upper)
    bounded.params = np.clip(psf.params, lower, upper)
    return bounded


def fitpsf(psf,image,cat,fitradius=None,method='qr',maxiter=10,minpercdiff=1.0,
           verbose=False, *, robust=False):
    """
    Fit PSF model to stars in an image.

    Parameters
    ----------
    psf : PSF object
       PSF object with initial parameters to use.
    image : CCDData object
       Image to use to fit PSF model to stars.
    cat : table
       Catalog with initial amp/x/y values for the stars to use to fit the PSF.
    fitradius : float, table
       The fitting radius.  If none is input then the initial PSF FWHM will be used.
    method : str, optional
       Method to use for solving the non-linear least squares problem: "qr",
       "svd", "cholesky", and "curve_fit".  Default is "qr".
    maxiter : int, optional
       Maximum number of iterations to allow.  Only for methods "qr", "svd", and "cholesky".
       Default is 10.
    minpercdiff : float, optional
       Minimum percent change in the parameters to allow until the solution is
       considered converged and the iteration loop is stopped.  Only for methods
       "qr" and "svd".  Default is 1.0.
    verbose : boolean, optional
       Verbose output.
    robust : bool, optional
       Use Huber residual weighting and batched C++ star fits for supported
       analytic PSFs. This path uses a bounded trust-region shape solve.
       Empirical PSFs and builds without the extension use the existing fit.

    Returns
    -------
    newpsf : PSF object
       New PSF object with the best-fit model parameters.
    pars : numpy array
       Array of best-fit model parameters
    perror : numpy array
       Uncertainties in "pars".
    psfcat : table
       Table of best-fitting amp/xcen/ycen values for the PSF stars.

    Example
    -------

    newpsf,pars,perror,psfcat = fitpsf(psf,image,cat)

    """

    t0 = time.time()
    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging   

    # Initialize the output catalog best-fitting values for the PSF stars
    dt = np.dtype([('id',int),('amp',float),('x',float),('y',float),('npix',int),('rms',float),
                   ('chisq',float),('ixmin',int),('ixmax',int),('iymin',int),('iymax',int)])
    psfcat = np.zeros(len(cat),dtype=dt)
    if 'id' in cat.colnames:
        psfcat['id'] = cat['id']
    else:
        psfcat['id'] = np.arange(len(cat))+1
    

    # Fitting the PSF to the stars
    #-----------------------------

    # Empirical PSF - done differently
    if type(psf)==models.PSFEmpirical:
        cube1 = starcube(cat,image,npix=psf.npix,fillvalue=np.nan,mask_aware=True)
        coords = (cat['x'].data,cat['y'].data)
        epsf1,nbadstar1,rms1 = mkempirical(cube1,order=psf.order,coords=coords,shape=psf._shape)
        initpsf = models.PSFEmpirical(epsf1,imshape=image.shape,order=psf.order,korder=psf._korder)
        pf = PSFFitter(initpsf,image,cat,fitradius=fitradius,verbose=False)
        # Fit the amp, xcen, ycen properly
        xdata = np.arange(pf.ntotpix)
        out = pf.model(xdata,[])
        # Put information into the psfcat table
        psfcat['amp'] = pf.staramp
        psfcat['x'] = pf.starxcen
        psfcat['y'] = pf.starycen
        psfcat['chisq'] = pf.starchisq
        psfcat['rms'] = pf.starrms
        psfcat['npix'] = pf.starnpix    
        for i in range(len(cat)):
            bbox = pf.bboxdata[i]
            psfcat['ixmin'][i] = bbox.ixmin
            psfcat['ixmax'][i] = bbox.ixmax
            psfcat['iymin'][i] = bbox.iymin
            psfcat['iymax'][i] = bbox.iymax        
        psfcat = Table(psfcat)
        # Remake the empirical EPSF    
        cube = starcube(psfcat,image,npix=psf.npix,fillvalue=np.nan,mask_aware=True)
        epsf,nbadstar,rms = mkempirical(cube,order=psf.order,coords=coords,shape=psf._shape)
        newpsf = models.PSFEmpirical(epsf,imshape=image.shape,order=psf.order,korder=psf._korder)
        if verbose:
            print('Median RMS: '+str(np.median(pf.starrms)))
            print('dt = %.2f sec' % (time.time()-t0))
        return newpsf, None, None, psfcat, pf

    
    original_psf = psf
    if type(psf) is models.PSFPenny:
        if fitradius is None:
            fitradius = 1.5 * psf.fwhm()
        psf = _bounded_penny(psf, fitradius)
    native_type = _native_psf_type(psf) if robust else None
    pf = PSFFitter(psf,image,cat,fitradius=fitradius,verbose=False,
                   valid_only=native_type is not None)
    xdata = np.arange(pf.ntotpix)
    initpar = psf.params.copy()
    method = str(method).lower()
    
    # Curve_fit
    if native_type is not None:
        bestpar, perror = _fit_robust_shape(pf, native_type, maxiter, minpercdiff)
    elif method=='curve_fit':
        # Perform the fitting
        bounds = psf.bounds if type(psf) is models.PSFPenny else (-np.inf, np.inf)
        bestpar,cov = curve_fit(pf.model,xdata,pf.imflatten,
                                sigma=pf.errflatten,p0=initpar,jac=pf.jac,bounds=bounds)
        perror = np.sqrt(np.diag(cov))
        
    # All other fitting methods
    else:
        # Iterate
        count = 0
        percdiff = 1e10
        bestpar = initpar.copy()

        dchisq = -1
        oldchisq = 1e30
        bounds = psf.bounds
        maxsteps = psf._steps
        while (count<maxiter and percdiff>minpercdiff and dchisq<0):
            # Get the Jacobian and model
            m,jac = pf.jac(xdata,*bestpar,retmodel=True)
            chisq = np.sum((pf.imflatten-m)**2/pf.errflatten**2)
            dy = pf.imflatten-m
            # Weights
            wt = 1/pf.errflatten**2
            # Solve Jacobian
            dbeta = lsq.jac_solve(jac,dy,method=method,weight=wt)

            # Perform line search
            alpha,new_dbeta = pf.linesearch(xdata,bestpar,dbeta,m,jac)
            
            if verbose:
                print('  pars = '+str(bestpar))
                print('  dbeta = '+str(dbeta))

            # Update the parameters
            oldpar = bestpar.copy()
            #bestpar = psf.newpars(bestpar,dbeta,bounds,maxsteps)
            bestpar = psf.newpars(bestpar,new_dbeta,bounds,maxsteps)  
            diff = np.abs(bestpar-oldpar)
            denom = np.abs(oldpar.copy())
            denom[denom==0] = 1.0  # deal with zeros
            percdiff = np.max(diff/denom*100)
            dchisq = chisq-oldchisq
            percdiffchisq = dchisq/oldchisq*100
            oldchisq = chisq
            count += 1
            
            if verbose:
                print('  '+str(count+1)+' '+str(bestpar)+' '+str(percdiff)+' '+str(chisq))
                
    # Make the best model
    if native_type is None:
        pf.model(xdata,*bestpar)
    
    # Estimate uncertainties
    if native_type is None and method != 'curve_fit':
        # Calculate covariance matrix
        cov = lsq.jac_covariance(jac,dy,wt=wt)
        perror = np.sqrt(np.diag(cov))
                
    pars = bestpar
    if verbose:
        print('Best-fitting parameters: '+str(pars))
        print('Errors: '+str(perror))
        print('Median RMS: '+str(np.median(pf.starrms)))

    # create the best-fitting PSF
    newpsf = original_psf.copy()
    newpsf._params = pars                

    # Output best-fitting values for the PSF stars as well
    dt = np.dtype([('id',int),('amp',float),('x',float),('y',float),('npix',int),('rms',float),
                   ('chisq',float),('ixmin',int),('ixmax',int),('iymin',int),('iymax',int)])
    psfcat = np.zeros(len(cat),dtype=dt)
    if 'id' in cat.colnames:
        psfcat['id'] = cat['id']
    else:
        psfcat['id'] = np.arange(len(cat))+1
    psfcat['amp'] = pf.staramp
    psfcat['x'] = pf.starxcen
    psfcat['y'] = pf.starycen
    psfcat['chisq'] = pf.starchisq
    psfcat['rms'] = pf.starrms
    psfcat['npix'] = pf.starnpix    
    for i in range(len(cat)):
        bbox = pf.bboxdata[i]
        psfcat['ixmin'][i] = bbox.ixmin
        psfcat['ixmax'][i] = bbox.ixmax
        psfcat['iymin'][i] = bbox.iymin
        psfcat['iymax'][i] = bbox.iymax        
    psfcat = Table(psfcat)
    if type(psf) is models.PSFPenny:
        limit = float(psf.bounds[1][4])
        psfcat.meta.update(PSFPWMAX=limit, PSFPWCAP=bool(pars[4] >= 0.999 * limit))

    if native_type is not None:
        pf.psf = newpsf.copy()
        pf.cat = psfcat

    if verbose:
        print('dt = %.2f sec' % (time.time()-t0))
        
    # Make the star models
    #starmodels = pf.starmodel(pars=pars)
    
    return newpsf, pars, perror, psfcat, pf

    
def _aligned_psf_stack(psf, image, catalog, fitradius):
    """Build a masked, aligned median stamp for fitting PSF shapes."""
    radius = min(max(fitradius, 3.0), psf.npix // 2)
    cube = starcube(catalog, image, npix=psf.npix, mask_aware=True,
                    aligned_radius=int(np.ceil(radius)))
    if collapse_psf_stack is not None:
        stack, _, _ = collapse_psf_stack(cube, True)
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            stack = np.nanmedian(cube, axis=2)
    valid = np.isfinite(stack)
    center = stack.shape[0] // 2
    y, x = np.ogrid[:stack.shape[0], :stack.shape[1]]
    fit_pixels = valid & ((x - center)**2 + (y - center)**2 <= radius**2)
    if not np.any(fit_pixels):
        return None
    peak = np.max(stack[fit_pixels])
    if peak <= 0:
        return None

    # Stack noise is a scaling for the robust seed fit, rather than an
    # uncertainty model for the final fit to the original stellar pixels.
    stack_image = CCDData(
        np.where(valid, stack, 0.0), error=np.full(stack.shape, 0.02 * peak),
        sky=np.zeros(stack.shape), mask=~valid,
    )
    stack_catalog = Table({"amp": [peak], "x": [float(center)], "y": [float(center)]})
    return stack_image, stack_catalog, radius, np.count_nonzero(fit_pixels)


def _robust_stack_seed(psf, image, catalog, fitradius, maxiter, minpercdiff):
    """Fit an analytic starting shape to a median stack of aligned stamps."""
    stack = _aligned_psf_stack(psf, image, catalog, fitradius)
    if stack is None:
        return None
    stack_image, stack_catalog, radius, count = stack
    if count <= len(psf.params) + 4:
        return None
    psf = _bounded_penny(psf, radius)
    fitter = PSFFitter(psf, stack_image, stack_catalog, fitradius=radius, valid_only=True)
    shape, _ = _fit_robust_shape(fitter, _native_psf_type(psf), maxiter, minpercdiff)
    return shape


def _score_psf_stars(psf, fitter, seeds):
    """Fit each PSF star on the same sky-subtracted pixels for either model."""
    scores = np.full(fitter.nstars, np.nan)
    catalog = np.full((fitter.nstars, 5), np.nan)
    for i, (x, y, start, count, seed) in enumerate(zip(
            fitter.xlist, fitter.ylist, fitter.pixstart, fitter.starnpix, seeds)):
        data = fitter.imflatten[start:start + count]
        error = fitter.errflatten[start:start + count]
        valid = np.isfinite(data) & np.isfinite(error) & (error > 0)
        if np.count_nonzero(valid) < 5 or not np.all(np.isfinite(seed)) or seed[0] <= 0:
            continue
        x, y, data, error = x[valid], y[valid], data[valid], error[valid]

        def residual(pars):
            return (psf(x, y, pars=pars) - data) / error

        amp, xc, yc = seed
        fit = least_squares(residual, seed, x_scale=(amp, 1, 1), max_nfev=25,
                            bounds=([0, xc - 2, yc - 2], [np.inf, xc + 2, yc + 2]))
        model = psf(x, y, pars=fit.x)
        flux = np.sum(model)
        if np.isfinite(flux) and flux > 0 and fit.x[0] > 0:
            difference = data - model
            scores[i] = 100 * np.sum(np.abs(difference)) / flux
            catalog[i, :3] = fit.x
            catalog[i, 3] = np.sqrt(np.mean(difference**2)) / fit.x[0]
            catalog[i, 4] = np.mean(fit.fun**2)
    return scores, catalog


def _psf_score_improves(before, after):
    median_before = float(np.median(before))
    median_after = float(np.median(after))
    fraction = float(np.mean(before > after))
    keep = (median_before - median_after >= max(0.5, 0.10 * median_before)
            and fraction >= 2 / 3)
    return keep, median_before, median_after, fraction


def _fit_stack_shape(psf, coordinates, center, target, radius, maxiter):
    """Fit unit-flux shapes at the center of an aligned PSF stack."""
    lower, upper = (np.array(bound, dtype=float, copy=True) for bound in psf.bounds)
    lower[:2] = np.maximum(lower[:2], 1e-6)
    if type(psf) is models.PSFPenny:
        upper[4] = _bounded_penny(psf, radius).bounds[1][4]
    if type(psf) is models.PSFMoffat:
        lower[3] = max(lower[3], 1.000001)

    def evaluate(shape):
        model, jac = psf.jac(coordinates, 1., *center, *shape, allpars=True, retmodel=True)
        jac = jac[:, 3:]
        flux = np.sum(model)
        unit = model / flux
        return unit - target, (jac - unit[:, None] * np.sum(jac, axis=0)) / flux

    result = least_squares(lambda shape: evaluate(shape)[0], np.clip(psf.params, lower, upper),
                           jac=lambda shape: evaluate(shape)[1], bounds=(lower, upper),
                           max_nfev=3 * maxiter)
    psf.params = result.x
    return 100 * float(np.sum(np.abs(result.fun)))


def _select_analytic_psf(gaussian, image, stars, fitradius, **fit_options):
    """Rank profiles by residual flux on the aligned stack."""
    psf, _, _, catalog, _ = gaussian
    stats = {'PSFMOD': 'gaussian', 'PSFMN': len(catalog)}
    if len(catalog) < 8:
        return gaussian, stats
    stack = _aligned_psf_stack(psf, image, catalog, fitradius)
    if stack is None:
        return gaussian, stats
    stamp, stack_catalog, radius, count = stack
    center = (stack_catalog['x'][0], stack_catalog['y'][0])
    y, x = np.indices(stamp.shape)
    valid = ~stamp.mask & ((x - center[0])**2 + (y - center[1])**2 <= radius**2)
    coordinates = np.array([x[valid], y[valid]])
    target = stamp.data[valid]
    flux = np.sum(target)
    if not np.isfinite(flux) or flux <= 0:
        return gaussian, stats
    target = target / flux

    shape = np.asarray(psf.params)
    beta = 2.5
    moffat_scale = np.sqrt(2 * np.log(2) / np.expm1(np.log(2) / beta))
    seeds = (
        ('gaussian', 'PSFMGAUS', shape.copy()),
        ('moffat', 'PSFMMOFF', [*(shape[:2] * moffat_scale), shape[2], beta]),
        ('penny', 'PSFMPEN', [*shape, 0.10, 2.5 * np.mean(shape[:2])]),
    )
    winner, best = None, None
    for name, key, params in seeds:
        if count <= len(params):
            continue
        try:
            candidate = models.psfmodel(name, params, npix=psf.npix, binned=psf.binned)
            score = _fit_stack_shape(candidate, coordinates, center, target, radius, fit_options['maxiter'])
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(score):
            continue
        stats[key] = score
        if best is None or best - score >= max(0.5, 0.10 * best):
            winner, best = (name, candidate), score

    if winner is None or winner[0] == 'gaussian' or 'PSFMGAUS' not in stats:
        return gaussian, stats
    name, candidate = winner
    try:
        refined = fitpsf(candidate, image, stars, fitradius=fitradius, **fit_options)
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return gaussian, stats
    model = refined[0]
    if not np.all(np.isfinite(model.params)) or (name == 'moffat' and model.params[3] <= 1):
        return gaussian, stats
    # An almost constant wing can trade off against the per-star sky in
    # refinement. Check the refined, sky-free shape against the stack.
    values = model(*coordinates, pars=[1., *center])
    flux = np.sum(values)
    if not np.isfinite(flux) or flux <= 0:
        return gaussian, stats
    refined_score = 100 * float(np.sum(np.abs(values / flux - target)))
    stats['PSFMREF'] = refined_score
    stats.update(refined[3].meta)
    unresolved_wing = name == 'penny' and (
        stats.get('PSFPWCAP', False) or model.params[4] > min(model.radius, fitradius)
    )
    if not np.isfinite(refined_score) or (unresolved_wing and refined_score >= stats['PSFMGAUS']):
        stats['PSFMRWHY'] = 'unconstrained Penny wing'
        return gaussian, stats
    stats['PSFMOD'] = name
    return refined, stats


def model_summary(stats):
    scores = ', '.join(f'{name} {stats[key]:.2f}%'
                       for name, key in (('Gaussian', 'PSFMGAUS'), ('Moffat', 'PSFMMOFF'),
                                         ('Penny', 'PSFMPEN')) if key in stats)
    detail = scores or 'too few usable PSF stars'
    return f"Automatic PSF selected {stats['PSFMOD']} ({stats['PSFMN']} stack stars): {detail}"


def _auto_lookup(psf, fitter, stars, order, korder, *, core=None):
    """Select a lookup correction by its paired PSF-star residual improvement."""
    stats = {'PSFLKMOD': 'auto', 'PSFLKUSE': False, 'PSFLKN': 0}
    if isinstance(psf, models.PSFEmpirical) or psf.haslookup:
        stats['PSFLKWHY'] = 'existing empirical model'
        stats['PSFLKUSE'] = psf.haslookup
        return psf, None, stats

    min_stars = 8 if order == 0 else 20
    seeds = np.column_stack((stars['amp'], stars['x'], stars['y']))
    usable = np.all(np.isfinite(seeds), axis=1) & (seeds[:, 0] > 0) & (fitter.starnpix >= 5)
    if np.count_nonzero(usable) < min_stars:
        stats['PSFLKWHY'] = 'too few PSF stars'
        return psf, None, stats

    if order == 1:
        x, y = models.relcoord(seeds[usable, 1], seeds[usable, 2], fitter.image.shape)
        design = np.column_stack((np.ones_like(x), x, y, x * y))
        if np.linalg.matrix_rank(design) < design.shape[1]:
            stats['PSFLKWHY'] = 'insufficient spatial coverage'
            return psf, None, stats

    before, _ = _score_psf_stars(psf, fitter, seeds)
    fitter.cat = stars[usable]
    builders = (True, False) if order == 0 and korder == 1 else (False,)
    for detector in builders:
        fitter.psf = psf.copy()
        fitter.mklookup(order, korder=korder, detector=detector, core=core if detector else None)
        candidate = fitter.psf
        stats['PSFLKBLD'] = 'detector' if detector else 'stack'
        if isinstance(candidate.lookup, models.CoreLookup):
            stats['PSFLKBLD'] = 'fine-core'
        if not np.all(np.isfinite(candidate.lookup._data)):
            stats['PSFLKWHY'] = 'invalid lookup table'
            continue
        after, fit = _score_psf_stars(candidate, fitter, seeds)
        valid = usable & np.isfinite(before) & np.isfinite(after)
        stats['PSFLKN'] = int(np.count_nonzero(valid))
        if stats['PSFLKN'] < min_stars:
            stats['PSFLKWHY'] = 'too few paired fits'
            continue

        keep, median_before, median_after, fraction = _psf_score_improves(before[valid], after[valid])
        stats.update(PSFLKPRE=median_before, PSFLKPOS=median_after, PSFLKFR=fraction)
        stats.update(PSFLKUSE=keep, PSFLKWHY='improvement' if keep else 'small or inconsistent improvement')
        if keep:
            return candidate, fit, stats
        # Try the aligned estimator when the detector solution clearly
        # degrades the PSF-star fit. Otherwise the analytic model suffices.
        if median_after - median_before < max(0.5, 0.10 * median_before):
            break
    return psf, None, stats


def lookup_summary(stats):
    detail = stats['PSFLKWHY']
    if 'PSFLKPRE' in stats:
        detail = (f"{stats['PSFLKPRE']:.2f}% to {stats['PSFLKPOS']:.2f}% median absolute "
                  f"residual flux, {stats['PSFLKFR']:.0%} of stars improved")
    decision = 'kept' if stats['PSFLKUSE'] else 'skipped'
    return f"Automatic PSF lookup {decision} ({stats['PSFLKN']} paired fits): {detail}"


def getpsf(psf,image,cat,fitradius=None,lookup=False,lorder=0,method='qr',subnei=False,
           allcat=None,maxiter=10,minpercdiff=1.0,reject=False,maxrejiter=3,verbose=False,
           *, robust=False, lookup_korder=1, model_auto=False, lookup_core=None):
    """
    Fit PSF model to stars in an image with outlier rejection of badly-fit stars.

    Parameters
    ----------
    psf : PSF object
       PSF object with initial parameters to use.
    image : CCDData object
       Image to use to fit PSF model to stars.
    cat : table
       Catalog with initial amp/x/y values for the stars to use to fit the PSF.
    fitradius : float, table
       The fitting radius.  If none is input then the initial PSF FWHM will be used.
    lookup : boolean, optional
       Use an empirical lookup table. Pass "auto" to keep it only if
       it improves the residual flux on the PSF stars. Default is False.
    model_auto : bool, optional
       Compare Gaussian, Moffat, and Penny on the same PSF stars before
       considering a lookup. The input PSF must be Gaussian.
    lookup_core : float, optional
       Radius in FWHM with full weight for a half-pixel lookup correction.
       Defaults to None for a uniform one-pixel lookup.
    lookup_korder : int, optional
       Lookup interpolation order. Use 1 for bilinear interpolation or 3
       for a cubic spline. Bilinear is the default.
    lorder : int, optional
       The order of the spatial variations (0=constant, 1=linear).  Default is 0.
    method : str, optional
       Method to use for solving the non-linear least squares problem: "qr",
       "svd", "cholesky", and "curve_fit".  Default is "qr".
    subnei : boolean, optional
       Subtract stars neighboring the PSF stars.  Default is False.
    allcat : table, optional
       Catalog of all objects in the image.  This is needed for bad PSF star
       rejection.
    maxiter : int, optional
       Maximum number of iterations to allow.  Only for methods "qr", "svd", and "cholesky".
       Default is 10.
    minpercdiff : float, optional
       Minimum percent change in the parameters to allow until the solution is
       considered converged and the iteration loop is stopped.  Only for methods
       "qr" and "svd".  Default is 1.0.
    reject : boolean, optional
       Reject PSF stars with high RMS values.  Default is False.
    robust : bool, optional
       Use a mask-aware aligned median stack to seed native Huber-loss
       fitting for analytic PSFs when available.
    maxrejiter : int, boolean
       Maximum number of PSF star rejection iterations.  Default is 3.
    verbose : boolean, optional
       Verbose output.

    Returns
    -------
    newpsf : PSF object
       New PSF object with the best-fit model parameters.
    pars : numpy array
       Array of best-fit model parameters
    perror : numpy array
       Uncertainties in "pars".
    psfcat : table
       Table of best-fitting amp/xcen/ycen values for the PSF stars.

    Example
    -------

    newpsf,pars,perror,psfcat = getpsf(psf,image,cat)

    """

    if not isinstance(lookup, (bool, np.bool_)) and lookup != 'auto':
        raise ValueError('lookup must be True, False, or "auto"')
    if lookup == 'auto' and lorder not in (0, 1):
        raise ValueError('automatic lookup requires lorder=0 or 1')

    if lookup_core is not None and (
        not np.isfinite(lookup_core) or lookup_core <= 0
        or not lookup or lorder != 0 or lookup_korder != 1
        or isinstance(psf, models.PSFEmpirical)
    ):
        raise ValueError('lookup_core requires a positive radius in FWHM and a constant bilinear lookup on an analytic PSF')

    if model_auto and (type(psf) is not models.PSFGaussian or psf.haslookup):
        raise ValueError('automatic model selection requires an analytic Gaussian seed')
    if model_auto and _native_psf_type(psf) is not None:
        robust = True

    t0 = time.time()
    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging   

    # Fitting radius
    auto_fitradius = fitradius is None
    if auto_fitradius:
        if type(psf)==models.PSFPenny:
            fitradius = psf.fwhm()*1.5
        else:
            fitradius = psf.fwhm()
        
    if model_auto and auto_fitradius:
        fitradius = min(psf.radius, 1.75 * fitradius)

    # subnei but no allcat input
    if subnei and allcat is None:
        raise ValueError('allcat is needed for PSF neighbor star subtraction')
        
    if 'id' not in cat.colnames:
        cat['id'] = np.arange(len(cat))+1
    psfcat = cat.copy()

    # Initializing output PSF star catalog
    dt = np.dtype([('id',int),('amp',float),('x',float),('y',float),('npix',int),('rms',float),
                   ('chisq',float),('ixmin',int),('ixmax',int),('iymin',int),('iymax',int),('reject',int)])
    outcat = np.zeros(len(cat),dtype=dt)
    outcat = Table(outcat)
    for n in ['id','x','y']:
        outcat[n] = cat[n]
    
    # Remove stars that are too close to the edge
    ny,nx = image.shape
    bd = (psfcat['x']<fitradius) | (psfcat['x']>(nx-1-fitradius)) | \
         (psfcat['y']<fitradius) | (psfcat['y']>(ny-1-fitradius))
    nbd = np.sum(bd)
    if nbd > 0:
        if verbose:
            print('Removing '+str(nbd)+' stars near the edge')
        psfcat = psfcat[~bd]

    # Generate an empirical image of the stars
    # and fit a model to it to get initial estimates
    if len(psfcat) == 0:
        raise ValueError("No usable PSF stars remain after the edge cut")
    if robust and _native_psf_type(psf) is not None:
        seed = _robust_stack_seed(psf, image, psfcat, fitradius, maxiter, minpercdiff)
        curpsf = psf.copy()
        if seed is not None:
            curpsf.params = seed
            if auto_fitradius:
                fitradius = curpsf.fwhm()
                if type(curpsf) == models.PSFPenny:
                    fitradius *= 1.5
            if verbose:
                print('Initial estimate from robust aligned PSF stack = '+str(seed))
        elif verbose:
            print('Aligned PSF stack has too few usable pixels. Using the supplied starting shape.')
    elif type(psf)!=models.PSFEmpirical:
        cube = starcube(psfcat,image,npix=psf.npix,fillvalue=np.nan)
        epsf,nbadstar,rms = mkempirical(cube,order=0)
        epsfim = CCDData(epsf,error=epsf.copy()*0+1,mask=~np.isfinite(epsf))
        stack_psf = _bounded_penny(psf, fitradius)
        pars,perror,mparams = stack_psf.fit(epsfim,pars=[1.0,psf.npix/2,psf.npix//2],allpars=True)
        initpar = mparams.copy()
        curpsf = psf.copy()
        curpsf.params = initpar
        if verbose:
            print('Initial estimate from empirical PSF fit = '+str(mparams))
    else:
        curpsf = psf.copy()
        initpar = psf.params.copy()
        
    # Outlier rejection iterations
    nrejiter = 0
    flag = 0
    nrejstar = 100
    fitrad = fitradius
    useimage = image.copy()
    while (flag==0):
        if verbose:
            print('--- Iteration '+str(nrejiter+1)+' ---')                

        # Update the fitting radius
        if nrejiter>0:
            if not model_auto:
                fitrad = curpsf.fwhm()
            elif auto_fitradius:
                fitrad = min(curpsf.radius, 1.75 * curpsf.fwhm())
        if verbose:
            print('  Fitting radius = %5.3f' % (fitrad))
                    
        # Reject outliers
        if reject and nrejiter>0:
            rms = np.asarray(pcat['rms'])
            finite = np.isfinite(rms)
            if not np.any(finite):
                break
            medrms = np.median(rms[finite])
            sigrms = mad_std(rms[finite])
            gd = np.flatnonzero(finite & (rms <= medrms + 3*sigrms))
            nrejstar = len(psfcat)-len(gd)
            if verbose:
                print('  RMS = %6.4f +/- %6.4f' % (medrms,sigrms))
                print('  Threshold RMS = '+str(medrms+3*sigrms))
                print('  Rejecting '+str(nrejstar)+' stars')
            if nrejstar>0:
                psfcat = psfcat[gd]

        # Subtract neighbors
        if nrejiter>0 and subnei:
            if verbose:
                print('Subtracting neighbors')
                # Find the neighbors in allcat
                # Fit the neighbors and PSF stars
                # Subtract neighbors from the image
                useimage = image.copy()  # start with original image
                useimage = subtractnei(useimage,allcat,cat,curpsf)
                
        # Fitting the PSF to the stars
        #-----------------------------
        newpsf,pars,perror,pcat,pf = fitpsf(curpsf,useimage,psfcat,fitradius=fitrad,method=method,
                                            maxiter=maxiter,minpercdiff=minpercdiff,verbose=verbose,
                                            robust=robust)
        
        # Add information into the output catalog
        _, ind1, ind2 = np.intersect1d(outcat['id'], pcat['id'], return_indices=True)
        outcat['reject'] = 1
        for n in pcat.columns:
            outcat[n][ind1] = pcat[n][ind2]
        outcat['reject'][ind1] = 0

        # Compare PSF parameters
        if type(newpsf)!=models.PSFEmpirical:
            pardiff = newpsf.params-curpsf.params
        else:
            pardiff = newpsf._data-curpsf._data
        sumpardiff = np.sum(np.abs(pardiff))
        curpsf = newpsf.copy()
        
        # Stopping criteria
        if reject is False or sumpardiff<0.05 or nrejiter>=maxrejiter or nrejstar==0: flag=1
        if (subnei or (reject and robust and maxrejiter > 0)) and nrejiter == 0: flag=0   # iterate at least once with neighbor subtraction
        
        nrejiter += 1
        
    outcat.meta.update(pcat.meta)
    if model_auto:
        (newpsf, pars, perror, pcat, pf), stats = _select_analytic_psf(
            (newpsf, pars, perror, pcat, pf), useimage, psfcat, fitrad,
            method=method, maxiter=maxiter, minpercdiff=minpercdiff, robust=robust,
        )
        pf.psf = newpsf.copy()
        pf.cat = pcat
        _, rows, fitted = np.intersect1d(outcat['id'], pcat['id'], return_indices=True)
        for name in pcat.colnames:
            outcat[name][rows] = pcat[name][fitted]
        outcat.meta.update(stats)
        if verbose:
            print(model_summary(stats))

    # Generate an empirical look-up table of corrections
    if lookup == 'auto':
        newpsf, lookup_fit, stats = _auto_lookup(newpsf, pf, pcat, lorder, lookup_korder, core=lookup_core)
        outcat.meta.update(stats)
        if lookup_fit is not None:
            valid = np.flatnonzero(np.isfinite(lookup_fit[:, 0]))
            _, out_rows, fit_rows = np.intersect1d(outcat['id'], pcat['id'][valid],
                                                  return_indices=True)
            for j, name in enumerate(('amp', 'x', 'y', 'rms', 'chisq')):
                outcat[name][out_rows] = lookup_fit[valid[fit_rows], j]
        if verbose:
            print(lookup_summary(stats))
    elif lookup:
        if verbose:
            print('Making empirical lookup table with order='+str(lorder))

        pf.psf = newpsf.copy()
        pf.cat = pcat
        pf.mklookup(lorder, korder=lookup_korder, core=lookup_core)
        # Fit the stars again and get new RMS values
        xdata = np.arange(pf.ntotpix)
        out = pf.model(xdata,*pf.psf.params)
        newpsf = pf.psf.copy()
        # Update information in the output catalog
        _, ind1, ind2 = np.intersect1d(outcat['id'], pcat['id'], return_indices=True)
        outcat['reject'] = 1
        outcat['reject'][ind1] = 0
        outcat['amp'][ind1] = pf.staramp[ind2]
        outcat['x'][ind1] = pf.starxcen[ind2]
        outcat['y'][ind1] = pf.starycen[ind2]
        outcat['rms'][ind1] = pf.starrms[ind2]
        outcat['chisq'][ind1] = pf.starchisq[ind2]                
        if verbose:
            print('Median RMS: '+str(np.median(pf.starrms)))            
            
    if verbose:
        print('dt = %.2f sec' % (time.time()-t0))
    
    return newpsf, pars, perror, outcat
