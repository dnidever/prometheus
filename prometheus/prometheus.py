#!/usr/bin/env python

"""PROMETHEUS.PY - PSF photometry

"""

__authors__ = 'David Nidever <dnidever@montana.edu?'
__version__ = '20210915'  # yyyymmdd


import os
import sys
import numpy as np
import warnings
from astropy.io import fits
from astropy.table import Table,vstack
import logging
import time
from . import detection, aperture, models, getpsf, allfit, utils, saturated
from .ccddata import CCDData
from .sky import sepsky
try:
    import __builtin__ as builtins # Python 2
except ImportError:
    import builtins # Python 3

    
def _psf_detection_kernel(psf, image_shape, mode):
    """Sample the learned PSF or a circular Gaussian on the same grid."""
    fwhm = psf.fwhm()
    if not np.isfinite(fwhm) or fwhm <= 0:
        raise ValueError("Detection requires a finite, positive PSF FWHM")
    radius = min(int(np.ceil(1.5 * fwhm)), int(np.ceil(psf.radius)))
    grid = np.arange(-radius, radius + 1)
    if mode == "gaussian":
        return np.exp(-0.5 * (grid / (fwhm / 2.35482))**2)
    yc, xc = (size // 2 for size in image_shape)
    y, x = np.meshgrid(yc + grid, xc + grid, indexing="ij")
    # The native detector cross-correlates this stamp with the image.
    return np.maximum(psf(x, y, [1.0, xc, yc]), 0.0)


def _automatic_pixel_integration(image, stars, detection_fwhm, npix):
    """Measure the observed core with a quick Gaussian fit to the PSF stars."""
    seed = models.PSFGaussian(
        [detection_fwhm / 2.35, 0.9 * detection_fwhm / 2.35, 0.0], npix=npix,
    )
    radius = min(max(detection_fwhm, 2.0), seed.radius)
    width = detection_fwhm
    source = 'detection'
    try:
        fitted, *_ = getpsf.fitpsf(seed, image, stars, fitradius=radius,
                                  robust=True, maxiter=5)
        measured = fitted.fwhm()
        if np.isfinite(measured) and measured > 0:
            width, source = measured, 'gaussian'
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        # The detection estimate still provides a sampling diagnostic.
        pass

    integrate = bool(width <= 2.0)
    return integrate, {'PSFBMOD': 'auto', 'PSFBIN': integrate,
                       'PSFBFWH': float(width), 'PSFBSRC': source}


# run PSF fitting on an image
def _residual_detection_error(error, model, fraction):
    """Pixel errors for detecting on a model-subtracted image.

    The residual under a subtracted star is uncertain by a fraction of the
    model (PSF mismatch), so that term is added in quadrature. Without it the
    next detection pass picks up rings of false sources around bright stars.
    """
    error = np.asarray(error, dtype=float)
    return np.sqrt(error**2 + (fraction * np.abs(np.asarray(model, dtype=float)))**2)


def _fit_all(psf, image, cat, method, fitradius, recenter, verbose, satwing):
    """Fit all stars, fitting saturated stars to their wings separately.

    Without saturated stars (no ``satstar`` column, or none set) this is
    :func:`prometheus.allfit.fit`. Otherwise:

    1. the saturated stars are fit to their unmasked wings, one at a time,
       with radius rhole + satwing*FWHM (:func:`saturated.fit_saturated`);
    2. the other stars are fit on the image minus that model;
    3. the saturated stars are fit again on the image minus the other stars.

    Parameters
    ----------
    psf : PSF object
        Prometheus PSF model.
    image : CCDData
        Image to fit.
    cat : astropy.table.Table
        All sources, with an optional boolean ``satstar`` column.
    method : str
        Fit method for the unsaturated stars (see allfit.fit).
    fitradius : float or None
        Fit radius in pixels for the unsaturated stars.
    recenter : bool
        Fit the centroids.
    verbose : int
        Verbosity level.
    satwing : float
        Fit radius beyond the hole for saturated stars, in units of the FWHM.

    Returns
    -------
    out : astropy.table.Table
        Fit results, one row per row of ``cat`` and in the same order.
    model : CCDData
        Model of all stars (no sky).
    sky : CCDData
        Sky image from the fit of the unsaturated stars.
    """
    issat = (np.asarray(cat['satstar'], bool) if 'satstar' in cat.colnames
             else np.zeros(len(cat), bool))
    if not np.any(issat):
        return allfit.fit(psf, image, cat, method=method, fitradius=fitradius,
                          recenter=recenter, verbose=(verbose >= 2))
    print = utils.getprintfunc()
    satcat = cat[issat]
    rhole = np.asarray(satcat['satrhole'], float)
    satradius = rhole + satwing * psf.fwhm()
    if verbose:
        print('Fitting %d saturated stars to their wings' % len(satcat))
    satout, satmodel = saturated.fit_saturated(psf, image, satcat, satradius,
                                               recenter=recenter, verbose=(verbose >= 2))
    others = cat[~issat]
    work = image.copy()
    work.data = np.asarray(image.data, dtype=float) - satmodel
    out, model, sky = allfit.fit(psf, work, others, method=method, fitradius=fitradius,
                                 recenter=recenter, verbose=(verbose >= 2))
    # Refit the saturated stars with their neighbors subtracted.
    work = image.copy()
    work.data = np.asarray(image.data, dtype=float) - np.asarray(model.data, dtype=float)
    seed = satcat.copy()
    seed['x'], seed['y'] = satout['x'], satout['y']
    satout, satmodel = saturated.fit_saturated(psf, work, seed, satradius,
                                               recenter=recenter, verbose=(verbose >= 2))
    model.data = np.asarray(model.data, dtype=float) + satmodel
    # Put the rows back in catalog order.
    for name in out.colnames:
        if name not in satout.colnames:
            satout[name] = np.zeros(len(satout), dtype=out[name].dtype)
    combined = vstack((out, satout[out.colnames]))
    order = np.concatenate((np.nonzero(~issat)[0], np.nonzero(issat)[0]))
    combined = combined[np.argsort(order)]
    return combined, model, sky


def run(image,psfname='gaussian',detmethod='native',iterdet=0,ndetsigma=1.5,snrthresh=5,
        psfsubnei=False,psffitradius=None,fitradius=None,npsfpix=51,binned=False,
        lookup=False,lorder=0,psftrim=None,recenter=True,reject=False,apcorr=False,
        timestamp=False,verbose=False,*,psfrobust=False,native_deblend=False,detresid_noise=0.1,
        detfwhm=3.0,det_filtered_noise=False,psf_detection="psf",fitmethod="sequential",
        lookup_korder=1,lookup_core=None,satstars=False,satkill=2.0,satwing=3.0,
        satringsnr=20.0):
    """
    Run PSF photometry on an image.

    Parameters
    ----------
    image : string or CCDData object
      The input image to fit.  This can be the filename or CCDData object.
    psfname : string, optional
      The name of the PSF type to use.  The options are "gaussian", "moffat",
      "penny", "gausspow", "sersic", "empirical", and "auto". Automatic
      selection compares Gaussian, Moffat, and Penny. Default is "gaussian".
    detmethod : string, optional
      Detection method. The options are "sep", "native", "peaks", "dao" and
      "iraf". "native" also selects native background and aperture
      measurements for the detection images. "peaks" uses the same
      background and apertures but detects local maxima of a matched-filter
      S/N map, which keeps blended stars apart in crowded fields; its
      threshold is the matched-filter S/N (ndetsigma of 3-5 is typical).
      Default is "native".
    native_deblend : bool, optional
       Split touching sources when using the native detector. Default is False.
    detresid_noise : float, optional
       PSF-model error as a fraction of the subtracted model, added in
       quadrature to the pixel errors of the residual image used by later
       detection iterations (iterdet>0). It stops PSF-mismatch residuals around
       bright stars from being detected as rings of faint sources.
       Default is 0.1 (chosen on DECam LMC data: removes the excess of
       detections around G 15-18 stars without losing real neighbours). Use 0
       for the old behaviour.
    iterdet : boolean, optional
      Number of iterations to use for detection.  Default is iterdet=0, meaning
       detection is only performed once.
    ndetsigma : float, optional
      Detection threshold in units of sigma.  Default is 1.5.
    detfwhm : float or None, optional
      Gaussian detection filter FWHM in pixels. Default is 3.0. Use
      None to disable smoothing in the native detector.
    det_filtered_noise : bool, optional
      Calibrate native detection thresholds using the filtered image.
      Default is False.
    psf_detection : {None, "psf", "gaussian"}, optional
      Bootstrap the PSF from an initial detection pass at at least 3 sigma
      and detect again on the original image using the learned PSF or a
      Gaussian of the same FWHM. Available with native and peaks detection.
      Default is "psf" for native detection. Set to None to use a single
      detection pass before fitting. Other detectors use one pass.
    snrthresh : float, optional
       Signal-to-Noise threshold for detections.  Default is 5.
    psfsubnei : boolean, optional
      Subtract neighboring stars to PSF stars when generating the PSF.  Default is False.
    psffitradius : float, optional
       The fitting readius when constructing the PSF (in pixels).  By default
          the FWHM is used.
    fitradius: float, optional
       The fitting radius when fitting the PSF to the stars in the image (in pixels).
         By default the PSF FWHM is used.
    fitmethod : str, optional
       Catalog fitting method. Default is "sequential", which fits all
       stars through a shared residual. Use "group" for grouped QR fitting.
       "qr" is accepted as an alias.
    npsfpix : int, optional
       The size of the PSF footprint.  Default is 51.
    binned : bool or {"auto"}, optional
       Integrate the analytic PSF over each pixel. With "auto", integrate
       when the observed Gaussian core is at most two pixels wide.
       Default is False.
    lookup : boolean, optional
        Use an empirical lookup table. Pass "auto" to assess the residual
        flux improvement on the PSF stars first. Default is False.
    lookup_core : float, optional
        Radius in FWHM for the optional fine core of a constant bilinear
        lookup. The default is a uniform one-pixel lookup grid.
    lookup_korder : int, optional
        Use 1 for bilinear empirical PSF or lookup interpolation in the native sequential
        fitter, or 3 for cubic spline interpolation. The default is 1.
    lorder : int, optional
       The order of the spatial variations (0=constant, 1=linear).  Default is 0.
    satstars : bool, optional
       Handle stars whose cores are masked (saturated so early that no valid
       core pixels remain). Each masked hole with a bright border becomes one
       source at the hole's center, detections on its ring are dropped, and
       the star is fit to its unmasked wings before the other stars (see
       prometheus.saturated). Output rows have satstar=True and detection
       flag bit 32. Default is False.
    satkill : float, optional
       Detections within rhole + satkill*FWHM of a saturated star are treated
       as ring fragments and removed. Later detection iterations (iterdet>0),
       which search the image with the saturated star subtracted, use
       min(satkill, 1). Default is 2.
    satwing : float, optional
       A saturated star is fit to the pixels within rhole + satwing*FWHM of
       its center. Default is 3.
    satringsnr : float, optional
       Minimum median S/N per pixel of the ring around a masked hole for it to
       count as a saturated star. Default is 20.
    psftrim: float, optional
       Trim the PSF size to a radius where "psftrim" fraction of flux is removed.  Default is None.
    recenter : boolean, optional
       Allow the centroids to be fit.  Default is True.
    reject : boolean, optional
       When constructin the PSF, reject PSF stars with high RMS values.  Default is False.
    psfrobust : bool, optional
       Use the C++ robust analytic PSF estimator. Default is False.
    apcorr : boolean, optional
       Apply aperture correction.  Default is False.
    timestamp : boolean, optional
         Add timestamp in verbose output (if verbose=True). Default is False.       
    verbose : boolean, optional
      Verbose output to the screen.  Default is False.

    Returns
    -------
    cat : table
       The output table of best-fit PSF values for all of the sources.
    model : CCDData object
       The best-fitting model for the stars (without sky).
    sky : CCDData object
       The background sky image used for the image.
    psf : PSF object
       The best-fitting PSF model.

    Example
    -------

    cat,model,sky,psf = prometheus.run(image,psfname='gaussian',verbose=True)

    """
    
    if not (isinstance(binned, (bool, np.bool_))
            or (isinstance(binned, str) and binned == 'auto')):
        raise ValueError('binned must be True, False, or "auto"')
    pixel_integration = {}

    # Set up the logger
    if timestamp and verbose:
        logger = utils.basiclogger()
        logger.handlers[0].setFormatter(logging.Formatter("%(asctime)s [%(levelname)-5.5s]  %(message)s"))
        logger.handlers[0].setStream(sys.stdout)
        builtins.logger = logger   # make it available globally across all modules

    start = time.time()        
    print = utils.getprintfunc() # Get print function to be used locally, allows for easy logging   
    
    # Load the file
    if isinstance(image,str):
        filename = image
        if verbose:
            print('Loading image from "'+filename+'"')
        image = CCDData.read(filename)
    if isinstance(image,CCDData) is False:
        raise ValueError('Input image must be a filename or CCDData object')

    if verbose:
        print('Image shape ',image.shape)
    
    residim = image.copy()
    sep_detection = str(detmethod).lower() == 'sep'
    if psf_detection not in (None, "psf", "gaussian"):
        raise ValueError('psf_detection must be None, "psf", or "gaussian"')
    if str(detmethod).lower() not in ("native", "peaks"):
        psf_detection = None
    fitmethod = str(fitmethod).lower()
    if fitmethod == "group":
        fitmethod = "qr"
    detection_kernel = None

    # Saturated stars (masked cores) are found once from the input mask.
    satcat = None
    if satstars:
        satcat = saturated.find_saturated(image, ring_snr=satringsnr)
        if verbose:
            print('%d saturated stars with masked cores' % len(satcat))

    def detect_and_measure(frame, threshold, kernel, iteration, fwhm_now=None):
        catalog = detection.detect(
            frame, method=detmethod, nsigma=threshold, fwhm=detfwhm,
            kernel=kernel, verbose=verbose, native_deblend=native_deblend,
            filtered_noise=det_filtered_noise,
        )
        if satcat is not None and len(satcat) and len(catalog):
            # Drop detections on the bright rings of saturated stars and,
            # on the first iteration, add one source per saturated star.
            if fwhm_now is None:
                # Before the PSF exists, use the median detected width
                # (falling back to the detection filter FWHM).
                widths = (np.asarray(catalog['fwhm'], float) if 'fwhm' in catalog.colnames
                          else np.array([]))
                widths = widths[np.isfinite(widths) & (widths > 0)]
                fwhm_now = float(np.median(widths)) if len(widths) else float(detfwhm or 3.0)
            # Later iterations search the residual image, where the saturated
            # star is already subtracted, so only the hole and its edge are
            # suppressed and real neighbors further out can be found.
            kill = satkill if iteration == 0 else min(satkill, 1.0)
            catalog, nfrag = saturated.suppress_fragments(catalog, satcat, fwhm_now, kill=kill)
            catalog['satstar'] = np.zeros(len(catalog), bool)
            catalog['satrhole'] = np.zeros(len(catalog), float)
            if iteration == 0:
                catalog = vstack((catalog, saturated.as_detections(satcat, catalog, fwhm_now)))
            if verbose:
                print('Removed %d ring fragments around saturated stars' % nfrag)
        if len(catalog):
            catalog['ndetiter'] = iteration + 1
            if verbose:
                print(str(len(catalog)) + ' objects detected')
                print('Step 2: Aperture photometry')
            catalog = aperture.aperphot(frame, catalog, method="sep" if sep_detection else "native")
        return catalog

    def select_detections(catalog):
        keep = (catalog['snr'] >= snrthresh) & np.isfinite(catalog['mag_auto'])
        if 'satstar' in catalog.colnames:
            # Aperture photometry is unreliable over a masked core.
            keep |= np.asarray(catalog['satstar'], bool)
        catalog = catalog[keep]
        catalog['id'] = np.arange(len(catalog)) + 1
        if verbose:
            print('%d objects left after S/N=%5.1f cut' % (len(catalog), snrthresh))
        return catalog

    # Processing steps
    #-----------------
    for niter in range(iterdet+1):

        if verbose and iterdet>0:
            print('--- Iteration = '+str(niter+1)+' ---')
    
        # 1) Detection
        #-------------
        if verbose:
            print('Step 1: Detection')
        if sep_detection:
            residim._skyfunc = sepsky
            residim._sky = None
        seed_pass = niter == 0 and psf_detection is not None
        threshold = max(ndetsigma, 3.0) if seed_pass else ndetsigma
        objects = detect_and_measure(residim, threshold, detection_kernel, niter,
                                     fwhm_now=psf.fwhm() if niter > 0 else None)
        if len(objects) == 0:
            if niter == 0:
                return None, None, None, None
            break
        objects = select_detections(objects)
        if len(objects) == 0:
            print('No objects passed S/N cut')
            if niter > 0:
                # Keep the results of the earlier iterations.
                break
            return None, None, None, None

        # 3) Construct the PSF
        #---------------------        
        #  only on first iteration
        if niter==0:
            if verbose:
                print('Step 3: Construct the PSF')
            # 3a) Estimate FWHM
            #------------------
            unsaturated = objects
            if 'satstar' in objects.colnames:
                unsaturated = objects[~np.asarray(objects['satstar'], bool)]
            fwhm = utils.estimatefwhm(unsaturated,verbose=verbose)
    
            # 3b) Pick PSF stars
            #------------------
            psfobj = utils.pickpsfstars(unsaturated,fwhm,verbose=verbose)

            
            # 3c) Construct the PSF iteratively
            #---------------------------------
            # Make the initial PSF slightly elliptical so it's easier to fit the orientation
            model_auto = psfname.lower() == 'auto'
            seed_name = 'gaussian' if model_auto else psfname
            if seed_name.lower() != 'empirical':
                if binned == 'auto':
                    integrate, pixel_integration = _automatic_pixel_integration(
                        image, psfobj, fwhm, npsfpix,
                    )
                    if verbose:
                        decision = 'enabled' if integrate else 'skipped'
                        width = pixel_integration['PSFBFWH']
                        source = pixel_integration['PSFBSRC']
                        print(f'Automatic pixel integration {decision} ({source} FWHM {width:.2f} px)')
                else:
                    integrate = bool(binned)
                seed_pars = [fwhm/2.35, 0.9*fwhm/2.35, 0.0]
                if seed_name.lower() == 'moffat':
                    # Moffat alpha for the measured FWHM at beta=2.5 (FWHM/2.35
                    # is a Gaussian sigma and would start the fit 3x too narrow).
                    beta = 2.5
                    scale = np.sqrt(2 * np.log(2) / np.expm1(np.log(2) / beta))
                    seed_pars = [seed_pars[0]*scale, seed_pars[1]*scale, 0.0, beta]
                initpsf = models.psfmodel(seed_name, seed_pars,
                                         binned=integrate, npix=npsfpix)
            else:
                initpsf = models.psfmodel(psfname,npix=npsfpix,imshape=image.shape,order=lorder,
                                       korder=lookup_korder)
            # run getpsf
            psf,psfpars,psfperror,psfcat = getpsf.getpsf(initpsf,image,psfobj,fitradius=psffitradius,
                                                         lookup=lookup,lorder=lorder,subnei=psfsubnei,
                                                         allcat=objects,reject=reject,verbose=(verbose>=2),
                                                         robust=psfrobust,lookup_korder=lookup_korder,
                                                         model_auto=model_auto,lookup_core=lookup_core)

            if model_auto and verbose and verbose < 2:
                print(getpsf.model_summary(psfcat.meta))
            if lookup == 'auto' and verbose and verbose < 2:
                print(getpsf.lookup_summary(psfcat.meta))

            # Trim the PSF
            if psftrim is not None:
                oldnpix = psf.npix
                psf.trim(psftrim)
                if verbose:
                    print('Trimming PSF size from '+str(oldnpix)+' to '+str(psf.npix))
            if verbose:
                print('Final PSF: '+str(psf))
                gd, = np.where(psfcat['reject']==0)
                print('Median RMS:  %.4f' % np.median(psfcat['rms'][gd]))
                
        if seed_pass:
            detection_kernel = _psf_detection_kernel(psf, image.shape, psf_detection)
            if verbose:
                print('Detecting again with the measured PSF')
            objects = detect_and_measure(residim, ndetsigma, detection_kernel, niter,
                                         fwhm_now=psf.fwhm())
            if len(objects) == 0:
                return None, None, None, None
            objects = select_detections(objects)
            if len(objects) == 0:
                return None, None, None, None

        # 4) Run on all sources
        #----------------------
        # If niter>0, then use combined object catalog
        if iterdet>0:
            # Add detection
            # Combine objects catalogs
            if niter==0:
                allobjects = objects.copy()
            else:
                objects['id'] = np.arange(len(objects))+1+np.max(allobjects['id'])
                allobjects = vstack((allobjects,objects))
            if 'group_id' in allobjects.keys():
                allobjects.remove_column('group_id')
        else:
            allobjects = objects
                
        if verbose:
            print('Step 4: Get PSF photometry for all '+str(len(allobjects))+' objects')
        psfout,model,sky = _fit_all(psf,image,allobjects,fitmethod,fitradius,recenter,
                                    verbose,satwing)
        
        # Construct residual image
        if iterdet>0:
            residim = image.copy()
            residim.data -= model.data
            if detresid_noise:
                residim._error = _residual_detection_error(image.error, model.data, detresid_noise)
            
        # Combine aperture and PSF columns
        outobj = allobjects.copy()
        # rename some columns for clarity
        outobj['x'].name = 'xc'
        outobj['y'].name = 'yc'
        outobj['a'].name = 'asemi'
        outobj['b'].name = 'bsemi'        
        outobj['flux'].name = 'sumflux'
        outobj.remove_columns(['cxx','cyy','cxy'])
        # copy over PSF output columns
        for n in psfout.columns:
            outobj[n] = psfout[n]
        outobj['psfamp'] = outobj['amp'].copy()
        outobj['amp_error'].name = 'psfamp_error'        
        outobj['flux'].name = 'psfflux'
        outobj['flux_error'].name = 'psfflux_error'        
        # change mag, magerr to psfmag, psfmag_error
        outobj['mag'].name = 'psfmag'
        outobj['mag_error'].name = 'psfmag_error'
        # put ID at the beginning
        cols = np.char.array(list(outobj.columns))
        newcols = ['id']+list(cols[cols!='id'])
        outobj = outobj[newcols]
        
    # 5) Apply aperture correction
    #-----------------------------
    if apcorr:
        if verbose:
            print('Step 5: Applying aperture correction')
        outobj,grow,cgrow = aperture.apercorr(psf,image,outobj,psfcat,verbose=verbose)

    outobj.meta.update(psfcat.meta)
    outobj.meta.update(pixel_integration)

    # Add exposure time correction
    exptime = image.header.get('exptime')
    if exptime is not None:
        if verbose:
            print('Applying correction for exposure time %.2f s' % exptime)
        outobj['psfmag'] += 2.5*np.log10(exptime)
        
    # Add coordinates if there's a WCS
    if image.wcs is not None:
        if image.wcs.has_celestial:
            if verbose:
                print('Adding RA/DEC coordinates to catalog')
            skyc = image.wcs.pixel_to_world(outobj['x'],outobj['y'])
            outobj['ra'] = skyc.ra
            outobj['dec'] = skyc.dec     
        
    if verbose:
        print('dt = %.2f sec' % (time.time()-start))

    # Breakdown logger
    if timestamp and verbose:
        del builtins.logger
        
    return outobj,model,sky,psf
