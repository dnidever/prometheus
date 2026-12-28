#!/usr/bin/env python

"""DETECTION.PY - Detection algorithms

"""

__authors__ = 'David Nidever <dnidever@montana.edu?'
__version__ = '20210912'  # yyyymmdd


import os
import sys
import numpy as np
import warnings
from astropy.io import fits
from astropy.table import Table
import astropy.units as u
from scipy.optimize import curve_fit, least_squares
from scipy.interpolate import interp1d
import copy
import logging
import time
from .ccddata import BoundingBox,CCDData
from .sky import nativesky, _require_sep
    
# A bunch of the Gaussian2D and Moffat2D code comes from astropy's modeling module
# https://docs.astropy.org/en/stable/_modules/astropy/modeling/functional_models.html

# Maybe x0/y0 should NOT be part of the parameters, and
# x/y should actually just be dx/dy (relative to x0/y0)

try:
    from ._models_cpp import detect_sources
except ImportError:
    detect_sources = None


def nativedetect(image, nsigma=1.5, fwhm=3.0, minarea=3, kernel=None,
                 maskthresh=0.0, segmentation_map=False, background=None,
                 *, deblend=False, deblend_sigma=2.0, deblend_cont=0.005,
                 filtered_noise=False):
    """Detect connected sources with a native threshold and optional smoothing.

    Thresholds use local pixel errors by default. Set filtered_noise=True
    to calibrate those errors against the filtered image on a spatial mesh.
    A component must have
    at least minarea connected pixels. Set deblend=True to split components
    at significant peaks. deblend_sigma sets the peak-to-saddle contrast in
    local error units and deblend_cont sets the minimum component flux fraction.
    Split objects carry flag bit 1.
    Use fwhm=None to disable Gaussian smoothing or supply a nonnegative
    kernel. If background is omitted, estimate it with the native mesh.
    """
    if detect_sources is None:
        raise ImportError("Build the Prometheus C++ extension to use native detection")
    if background is None:
        background = image.sky if image._skyfunc is nativesky else nativesky(image)
    mask = (np.empty(0, dtype=bool) if image.mask is None
            else np.asarray(image.mask) > maskthresh)
    if kernel is None:
        if fwhm is None:
            kernel = np.ones(1, dtype=np.float32)
        else:
            if not np.isfinite(fwhm) or fwhm <= 0:
                raise ValueError("FWHM must be positive and finite")
            radius = int(round(1.6 * fwhm)) // 2
            index = np.arange(-radius, radius + 1, dtype=float)
            kernel = np.exp(-0.5 * (index / (fwhm / 2.35))**2)
    kernel = np.asarray(kernel, dtype=np.float32)
    if (not np.all(np.isfinite(kernel)) or np.any(kernel < 0) or not np.any(kernel > 0)):
        raise ValueError("The detection kernel must have finite nonnegative weights and positive sum")
    catalog, labels = detect_sources(
        image.data, background, image.error, mask, kernel, nsigma, minarea, segmentation_map,
        deblend, deblend_sigma, deblend_cont, filtered_noise,
    )
    names = ("x", "y", "a", "b", "theta", "flux", "cflux", "npix",
             "xmin", "xmax", "ymin", "ymax", "flags", "peak", "xpeak",
             "ypeak", "thresh", "fwhm")
    integer_columns = {"npix", "xmin", "xmax", "ymin", "ymax", "flags", "xpeak", "ypeak"}
    objects = Table({
        name: catalog[:, index].astype(int) if name in integer_columns else catalog[:, index]
        for index, name in enumerate(names)
    })
    objects["id"] = np.arange(1, len(objects) + 1)
    cos, sin = np.cos(objects["theta"]), np.sin(objects["theta"])
    a2, b2 = objects["a"]**2, objects["b"]**2
    objects["cxx"] = cos**2 / a2 + sin**2 / b2
    objects["cyy"] = sin**2 / a2 + cos**2 / b2
    objects["cxy"] = 2 * cos * sin * (1 / a2 - 1 / b2)
    return (objects, labels) if segmentation_map else objects


def peakdetect(image, nsigma=4.0, fwhm=3.0, kernel=None, maskthresh=0.0,
               background=None, min_separation=1):
    """Detect point sources as local maxima of a matched-filter S/N map.

    Each pixel is weighted by its inverse variance and the image is
    cross-correlated with the kernel (by default a Gaussian with the given
    FWHM; pass the PSF stamp once it is known). The S/N of the
    kernel-weighted flux at each pixel is

        snr = sum(K d / s^2) / sqrt(sum(K^2 / s^2)),

    which has unit variance for independent pixel errors. Peaks are local
    maxima of this map above nsigma within (2*min_separation+1)^2 pixel
    boxes, so blended stars are kept apart as long as their maxima are
    distinct. This suits crowded fields, where connected-component
    detection merges neighbours. Positions are refined with a parabola
    through the 3x3 S/N values. Masked and invalid pixels carry no weight.

    Returns a table with the columns of nativedetect(). a, b and fwhm come
    from the curvature of the log intensity at the peak pixel; where that
    is undefined (noise, flat tops) they take the kernel width and flag
    bit 16 is set. flux is the kernel-weighted flux estimate.
    """
    from scipy.ndimage import maximum_filter
    from scipy.signal import fftconvolve
    if background is None:
        background = image.sky if image._skyfunc is nativesky else nativesky(image)
    data = np.asarray(image.data, dtype=float) - np.asarray(background, dtype=float)
    error = np.asarray(image.error, dtype=float)
    good = np.isfinite(data) & np.isfinite(error) & (error > 0)
    if image.mask is not None:
        good &= ~(np.asarray(image.mask) > maskthresh)
    weight = np.zeros(data.shape)
    weight[good] = 1.0 / error[good]**2
    data = np.where(good, data, 0.0)
    if kernel is None:
        if fwhm is None or not np.isfinite(fwhm) or fwhm <= 0:
            raise ValueError("Peak detection needs a positive FWHM or a kernel")
        radius = max(int(np.ceil(1.5 * fwhm)), 1)
        index = np.arange(-radius, radius + 1, dtype=float)
        kernel = np.exp(-0.5 * (index / (fwhm / 2.35482))**2)
    kernel = np.asarray(kernel, dtype=float)
    if kernel.ndim == 1:
        kernel = np.outer(kernel, kernel)
    if (kernel.ndim != 2 or kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0
            or not np.all(np.isfinite(kernel)) or np.any(kernel < 0) or not np.any(kernel > 0)):
        raise ValueError("The detection kernel must be odd-sized, finite, nonnegative and nonzero")
    kernel = kernel / kernel.max()
    flipped = kernel[::-1, ::-1]
    numerator = fftconvolve(data * weight, flipped, mode='same')
    information = fftconvolve(weight, flipped**2, mode='same')
    usable = information > 1e-8 * np.max(information)
    snr = np.full(data.shape, -np.inf)
    snr[usable] = numerator[usable] / np.sqrt(information[usable])
    size = 2 * int(min_separation) + 1
    local = maximum_filter(np.where(np.isfinite(snr), snr, -np.inf), size=size, mode='constant', cval=-np.inf)
    peak = (snr == local) & (snr > nsigma) & good
    ny, nx = data.shape
    peak[0, :] = peak[-1, :] = False
    peak[:, 0] = peak[:, -1] = False
    yy, xx = np.nonzero(peak)
    def offset(minus, centre, plus):
        curvature = minus - 2 * centre + plus
        with np.errstate(divide='ignore', invalid='ignore'):
            shift = np.where(curvature < 0, 0.5 * (minus - plus) / curvature, 0.0)
        return np.clip(np.nan_to_num(shift), -0.5, 0.5)
    dx = offset(snr[yy, xx - 1], snr[yy, xx], snr[yy, xx + 1])
    dy = offset(snr[yy - 1, xx], snr[yy, xx], snr[yy + 1, xx])
    ky, kx = np.mgrid[-(kernel.shape[0] // 2):kernel.shape[0] // 2 + 1,
                      -(kernel.shape[1] // 2):kernel.shape[1] // 2 + 1]
    total = kernel.sum()
    sx = np.sqrt(np.sum(kernel * kx**2) / total)
    sy = np.sqrt(np.sum(kernel * ky**2) / total)
    n = len(xx)
    flux = numerator[yy, xx] / information[yy, xx] * np.sum(kernel)
    objects = Table()
    objects['x'] = xx + dx
    objects['y'] = yy + dy
    # Per-source width from the curvature of the log intensity at the peak
    # pixel (exact for a Gaussian core and insensitive to neighbours a few
    # pixels away); fall back to the kernel width where it is undefined.
    with np.errstate(divide='ignore', invalid='ignore'):
        logc = np.log(data[yy, xx])
        cx2 = np.log(data[yy, xx - 1]) - 2 * logc + np.log(data[yy, xx + 1])
        cy2 = np.log(data[yy - 1, xx]) - 2 * logc + np.log(data[yy + 1, xx])
        wx = np.sqrt(-1.0 / cx2)
        wy = np.sqrt(-1.0 / cy2)
    measured = np.isfinite(wx) & np.isfinite(wy) & (wx > 0.3) & (wy > 0.3) & (wx < 10 * sx) & (wy < 10 * sy)
    wx = np.where(measured, wx, sx)
    wy = np.where(measured, wy, sy)
    objects['a'] = np.maximum(wx, wy)
    objects['b'] = np.minimum(wx, wy)
    objects['theta'] = np.where(wx >= wy, 0.0, np.pi / 2)
    objects['flux'] = flux
    objects['cflux'] = numerator[yy, xx]
    objects['npix'] = np.full(n, kernel.size, dtype=int)
    hx, hy = kernel.shape[1] // 2, kernel.shape[0] // 2
    objects['xmin'] = np.maximum(xx - hx, 0)
    objects['xmax'] = np.minimum(xx + hx, nx - 1)
    objects['ymin'] = np.maximum(yy - hy, 0)
    objects['ymax'] = np.minimum(yy + hy, ny - 1)
    edge = (xx - hx < 0) | (xx + hx > nx - 1) | (yy - hy < 0) | (yy + hy > ny - 1)
    objects['flags'] = (np.where(edge, 8, 0) | np.where(measured, 0, 16)).astype(int)
    objects['peak'] = data[yy, xx]
    objects['xpeak'] = xx.astype(int)
    objects['ypeak'] = yy.astype(int)
    objects['thresh'] = np.full(n, float(nsigma))
    objects['fwhm'] = 2.35482 * np.sqrt(wx * wy)
    objects['snr_detect'] = snr[yy, xx]
    objects['id'] = np.arange(1, n + 1)
    cos, sin = np.cos(objects['theta']), np.sin(objects['theta'])
    a2, b2 = objects['a']**2, objects['b']**2
    objects['cxx'] = cos**2 / a2 + sin**2 / b2
    objects['cyy'] = sin**2 / a2 + cos**2 / b2
    objects['cxy'] = 2 * cos * sin * (1 / a2 - 1 / b2)
    return objects


def plotobj(image,objects):
    """ Plot objects on top of image."""


    # plot background-subtracted image
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    fig, ax = plt.subplots()
    m, s = np.mean(image.data), np.std(image.data)
    im = ax.imshow(image.data, interpolation='nearest', cmap='gray',
                   vmin=m-s, vmax=m+s, origin='lower')

    # plot an ellipse for each object
    for i in range(len(objects)):
        if 'a' in objects.colnames:        
            e = Ellipse(xy=(objects['x'][i], objects['y'][i]),
                        width=6*objects['a'][i],
                        height=6*objects['b'][i],
                        angle=objects['theta'][i] * 180. / np.pi)
        elif 'fwhm' in objects.colnames:
            e = Ellipse(xy=(objects['x'][i], objects['y'][i]),
                        width=3*objects['fwhm'][i],
                        height=3*objects['fwhm'][i],
                        angle=0.0)
        else:
            e = Ellipse(xy=(objects['x'][i], objects['y'][i]),
                        width=10.0, height=10.0, angle=0.0)
        e.set_facecolor('none')
        e.set_edgecolor('red')
        ax.add_artist(e)

def sepdetect(image,nsigma=1.5,fwhm=3.0,minarea=3,deblend_nthresh=32,
              deblend_cont=0.000015,kernel=None,maskthresh=0.0,
              segmentation_map=False):
    """ 
    Detection with sep.

    Parameters
    ----------
    image : CCDData object
       Image on which to run sep for detection.
    nsigma : float, optional
       Detection level in units of sigma.  Default is 1.5.
    fwhm : float, optional
       Initial guess fwhm to use.  Default is 3.0.
    minarea : int, optional
       Minimum number of pixels for a detection.  Default is 3.
    deblend_ntresh : int, optional
       Deblending number of thresholds.  Default is 32.
    deblend_cont : float, optional
       Deblending contrast.  Default is 0.000015.
    kernel : numpy array, optional
       Matched filter smoothing kernel.  Default is to construct
         it using the fwhm value.
    maskthresh : float, optional
       Mask threshold.  Default is 0.0.
    segmentation_map : bool, optional
       Return segmentation map.  Default is False.

    Returns
    -------
    objects : table
       Table of the detected objects and properties.
    segmap : numpy array
       Segmentation map if segmentation_map=True was input.

    Example
    -------

    objects = sepdetect(image)

    """
    
    # matched filter
    #  by default a 3x3 kernel is used
    #  to turn off use filter_kernel=None
    #  for optimal detection the kernel size should be approximately the PSF
    if fwhm is not None and kernel is None:
        npix = np.round(1.6*fwhm)
        if npix % 2 == 0: npix += 1
        npix = int(npix)
        x = np.arange(npix).astype(float)-npix//2
        kernel = np.exp(-0.5*( x.reshape(-1,1)**2 + x.reshape(1,-2)**2 )/(fwhm/2.35)**2)
        #kernel = np.array([[1., 2., 3., 2., 1.],
        #                   [2., 3., 5., 3., 2.],
        #                   [3., 5., 8., 5., 3.],
        #                   [2., 3., 5., 3., 2.],
        #                   [1., 2., 3., 2., 1.]])
        #objects = sep.extract(data, thresh, filter_kernel=kernel)
        #kernel = np.array([[1,2,1], [2,4,2], [1,2,1]])  # default 3x3 kernel

            
    # Detection with SEP
    #  NOTE! filter_type='matched' for some reason causes ploblems when 2D error array is input

    # Get C-continuous data
    data,error,mask,sky = image.ccont
    out = _require_sep().extract(data-sky, nsigma, filter_kernel=kernel,minarea=minarea,
                      clean=False,mask=mask, err=error,
                      maskthresh=maskthresh,deblend_nthresh=deblend_nthresh,
                      deblend_cont=deblend_cont,filter_type='conv',
                      segmentation_map=segmentation_map)
    if segmentation_map:
        objects,segmap = out
    else:
        objects = out
    nobj = len(objects)
    objects = Table(objects)
    objects['id'] = np.arange(nobj)+1
    objects['fwhm'] = np.sqrt(objects['a']*objects['b'])*2.35
    objects['flag'].name = 'flags'

    # Make sure theta's are between -90 and +90 deg (in radians)
    hi = objects['theta']>0.5*np.pi
    if np.sum(hi)>0:
        objects['theta'][hi] -= np.pi
    lo = objects['theta']<-0.5*np.pi    
    if np.sum(lo)>0:
        objects['theta'][lo] += np.pi
        
    if segmentation_map:
        return objects,segmap
    else:
        return objects
    
def daodetect(image,nsigma=1.5,fwhm=3.0):
    """ 
    Detection with photutils's DAOFinder.

    Parameters
    ----------
    image : CCDData object
       Image on which to run sep for detection.
    nsigma : float, optional
       Detection level in units of sigma.  Default is 1.5.
    fwhm : float, optional
       Initial guess fwhm to use.  Default is 3.0.
 
    Returns
    -------
    objects : table
       Table of the detected objects and properties.

    Example
    -------

    objects = daodetect(image)

    """

    from photutils.detection import DAOStarFinder

    threshold = np.median(image.error)*nsigma
    daofind = DAOStarFinder(fwhm=fwhm, threshold=threshold)
    objects = daofind(image.data-image.sky, mask=image.mask)
    if objects is not None:
        for axis in ('x', 'y'):
            name = f'{axis}_centroid' if f'{axis}_centroid' in objects.colnames else f'{axis}centroid'
            objects.rename_column(name, axis)

    return objects
    
def irafdetect(image,nsigma=1.5,fwhm=3.0):
    """
    Detection with photutil's IRAFFinder.

    Parameters
    ----------
    image : CCDData object
       Image on which to run sep for detection.
    nsigma : float, optional
       Detection level in units of sigma.  Default is 1.5.
    fwhm : float, optional
       Initial guess fwhm to use.  Default is 3.0.
 
    Returns
    -------
    objects : table
       Table of the detected objects and properties.

    Example
    -------

    objects = irafdetect(image)

    """
    from photutils.detection import IRAFStarFinder

    threshold = np.median(image.error)*nsigma        
    iraffind = IRAFStarFinder(fwhm=fwhm, threshold=threshold)
    objects = iraffind(image.data-image.sky, mask=image.mask)
    if objects is not None:
        for axis in ('x', 'y'):
            name = f'{axis}_centroid' if f'{axis}_centroid' in objects.colnames else f'{axis}centroid'
            objects.rename_column(name, axis)

    return objects

def peaks(image,nsigma=1.5,thresh=None):
    """
    Detect peaks in an image.

    Parameters
    ----------
    image : CCDData object
       Image on which to run sep for detection.
    nsigma : float, optional
       Detection level in units of sigma.  Default is 1.5.
    thresh : float, optional
       Absolute threshold for detection.
 
    Returns
    -------
    objects : table
       Table of the detected peaks.

    Example
    -------

    objects = peaks(image)

    """

    # Comparison between image_max and im to find the coordinates of local maxima
    data = image.data-image.sky
    err = image.error
    from skimage.feature import peak_local_max

    coordinates = peak_local_max(data, threshold_abs=thresh, min_distance=3)
    xind = coordinates[:,1]
    yind = coordinates[:,0]    
    
    # Check that they are above the error limit
    nthresh = data[yind,xind]/(nsigma*err[yind,xind])
    if image.mask is None:
        gd, = np.where(nthresh >= 1.0)
    else:
        gd, = np.where((nthresh >= 1.0) & (image.mask[yind,xind]==False))
    nobj = len(gd)
    dtype = np.dtype([('id',int),('x',float),('y',float),('nthresh',float)])
    objects = np.zeros(nobj,dtype=dtype)
    objects['id'] = np.arange(nobj)+1
    objects['x'] = xind[gd]
    objects['y'] = yind[gd]
    objects['nthresh'] = nthresh[gd]
    return objects
    
def detect(image,method='native',nsigma=1.5,fwhm=3.0,minarea=3,deblend_nthresh=32,
           deblend_cont=0.000015,kernel=None,maskthresh=0.0,verbose=False,
           segmentation_map=False, *, native_deblend=False, deblend_sigma=2.0, filtered_noise=False):
    """
    Detection algorithm

    Parameters
    ----------
    image : CCDData object
       The image to detect sources in.
    method : str, optional
       Method to use.  Options are sep, native, peaks, dao, and iraf.  Default is native.
       "peaks" finds local maxima of a matched-filter S/N map and keeps
       blended stars apart; use it in crowded fields.
    nsigma : float, optional
       Detection threshold in number of sigma.  Default is 1.5.
    fwhm : float, optional
       Estimate for PSF full width at half maximum.  Default is 3.0.
    minarea : int, optional
       Minimum area requirement for an object (sep only).  Default is 3.
    deblend_nthresh : int, optional
       Number of deblending thresholds (sep only).  Default is 32.
    deblend_cont : float, optional
       Minimum contrast ratio used for object deblending (SEP and native).
         Default is 0.000015.  To entirely disable deblending, set to 1.0.
    kernel : numpy array, optional
        Filter kernel used for on-the-fly filtering (used to
        enhance detection). Default is a 3x3 array.
    maskthresh : float, optional
       Threshold for a pixel to be masked (sep only). Default is 0.0.
    verbose : boolean, optional
       Verbose output to the screen.

    native_deblend : bool, optional
       Split touching components in the native detector. Default is False.
    deblend_sigma : float, optional
       Peak-to-saddle contrast in local error units for native deblending.
    filtered_noise : bool, optional
       For native detection, estimate the local noise scale after filtering.
       Default is False.

    Returns
    -------
    objects : astropy Table
       Table of objects with centroids.
    segmap : numpy array
       Segmentation when requested with sep or native.

    Example
    -------

    obj = detect(image,nsigma=1.5,fwhm=4.0)

    """

    if isinstance(image,CCDData) is False:
        raise ValueError("Image must be a CCDData object")

    # Detection method
    method = str(method).lower()

    if verbose:
        print('Detection method = '+method)
        print('Nsigma = %5.2f' % nsigma)
        
    # SEP
    if method=='sep':
        return sepdetect(image,nsigma=nsigma,minarea=minarea,fwhm=fwhm,
                         maskthresh=maskthresh,deblend_nthresh=deblend_nthresh,
                         deblend_cont=deblend_cont,kernel=kernel,
                         segmentation_map=segmentation_map)
    elif method == 'peaks':
        return peakdetect(image, nsigma=nsigma, fwhm=fwhm, kernel=kernel,
                          maskthresh=maskthresh)
    elif method == 'native':
        return nativedetect(image, nsigma=nsigma, fwhm=fwhm, minarea=minarea,
                            kernel=kernel, maskthresh=maskthresh,
                            segmentation_map=segmentation_map, deblend=native_deblend,
                            deblend_sigma=deblend_sigma, deblend_cont=deblend_cont,
                            filtered_noise=filtered_noise)


    # DAOFinder
    elif method=='dao':
        return daodetect(image,nsigma=nsigma,fwhm=fwhm)
        return objects
        
    # IRAFFinder
    elif method=='iraf':
        return irafdetect(image,nsigma=nsigma,fwhm=fwhm)
        return objects
        
    else:
        raise ValueError('Only sep, native, peaks, dao or iraf methods supported')
