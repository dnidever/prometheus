import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from astropy.table import Table
from scipy import optimize
import astropy.units as u
from . import models, groupfit_cpp, leastsquares as lsq, utils
from .ccddata import CCDData

try:
    from ._models_cpp import forced_amplitudes_f32, forced_amplitudes_f64
except ImportError:
    forced_amplitudes_f32 = forced_amplitudes_f64 = None

try:
    from ._models_cpp import forced_recenter_f32, forced_recenter_f64
except ImportError:
    forced_recenter_f32 = forced_recenter_f64 = None

try:
    from ._models_cpp import forced_bilinear_lookup
except ImportError:
    forced_bilinear_lookup = False

# ALLFRAME-like forced photometry

# also see multifit.py

def getimageinfo(files, verbose=True):
    """
    Gather information about the images.

    Parameters
    ----------
    files : list
       List of image FITS files.  There should be associated _prometheus.fits
        that include the PSF and source catalog.

    Returns
    -------
    iminfo : table
       List of dictionaries with information on the FITS files including the
        header, WCS, PSF, source catalog, but not the image itself.

    Example
    -------

    iminfo = getimageinfo(files)

    """

    # Load images headers and WCS
    iminfo = []
    nfiles = len(files)
    for i in range(nfiles):
        if verbose:
            print('Image {:d}  {:s}'.format(i+1,files[i]))
        if os.path.exists(files[i])==False:
            print(files[i],' not found')
            continue
        prfile = files[i].replace('.fits','_prometheus.fits')            
        if os.path.exists(prfile)==False:
            print(prfile,' not found')
            continue
        # Load header
        head1 = fits.getheader(files[i],0)
        wcs1 = WCS(head1)
        # Load source table and PSF model from prometheus output file
        tab1 = Table.read(prfile,1)
        for c in tab1.colnames: tab1[c].name = c.lower()
        psf1 = models.read(prfile,4)
        dateobs = head1['DATE-OBS']
        jd = Time(dateobs).jd
        exptime = head1.get('exptime', 1.0)
        filt = '_'.join(head1.get('filter', 'unknown').split())
        nx = head1['NAXIS1']
        ny = head1['NAXIS2']        
        cencoo = wcs1.pixel_to_world(nx//2,ny//2)
        vra,vdec = wcs1.wcs_pix2world([0,nx-1,nx-1,0],[0,0,ny-1,ny-1],0)        
        iminfo.append({'file':files[i],
                       'header':head1,'dateobs':dateobs,'jd':jd,'exptime':exptime,'filter':filt,
                       'nx':nx,'ny':ny,'wcs':wcs1,'cenra':cencoo.ra.deg,'cendec':cencoo.dec.deg,
                       'vra':vra,'vdec':vdec,'table':tab1,'psf':psf1,'startmeas':-1,'nmeas':-1,
                       'imchisq':0.0,'srcchisq':0.0})

    return iminfo
    
def makemastertab(images,dcr=1.0,mindet=2):
    """
    Make master star list from individual image star catalogs.

    Parameters
    ----------
    images : list
       List of dictionaries containing the WCS and catalog
        information.
    dcr : float, optional
       Cross-matching radius in arcsec.  Default is 1.0 arcsec.
    mindet : int, optional
       Minimum number of detections to be counted in master list.
        Default is 2.

    Returns
    -------
    mastertab : table
       Table of unique sources in the images.

    Example
    -------

    mastertab = mkmastertab(images)

    """

    master = Table(names=('ra', 'dec', 'amp', 'flux', 'nmeas'),
                   dtype=(float, float, float, float, int))
    for image in images:
        cat = image['table']
        observed = SkyCoord(cat['ra'], cat['dec'], unit='deg')
        matched = np.zeros(len(cat), dtype=bool)
        if len(master) and len(cat):
            known = SkyCoord(master['ra'], master['dec'], unit='deg')
            source, detection, separation, _ = search_around_sky(known, observed, dcr*u.arcsec)
            used = np.zeros(len(master), dtype=bool)
            for j in np.argsort(separation):
                m, k = source[j], detection[j]
                if used[m] or matched[k]:
                    continue
                used[m] = matched[k] = True
                n = master['nmeas'][m] + 1
                east, north = known[m].spherical_offsets_to(observed[k])
                center = known[m].spherical_offsets_by(east / n, north / n)
                master['ra'][m], master['dec'][m] = center.ra.deg, center.dec.deg
                for dest, src in (('amp', 'psfamp'), ('flux', 'psfflux')):
                    master[dest][m] += (cat[src][k] - master[dest][m]) / n
                master['nmeas'][m] = n
        for k in np.flatnonzero(~matched):
            master.add_row((observed.ra.deg[k], observed.dec.deg[k],
                            cat['psfamp'][k], cat['psfflux'][k], 1))
    if mindet is not None:
        master = master[master['nmeas'] >= mindet]
    master['objid'] = np.arange(1, len(master) + 1)
    return master


def initialize_catalogs(iminfo,mastertab,verbose=True):
    """
    Initialize the object and measurement array.

    Parameters
    ----------
    iminfo : list
       List of information on the image files.
    mastertab : table
       Master list of sources.

    Returns
    -------
    objtab : table
       Catalog of unique objects.
    meastab : table
       Catalog of individual measurements.
    objindex : list
       List of measurement indices for each object.
    iminfo : table
       List of information on the image files.  Now
        overlap information has been added.

    Example
    -------

    objtab,meastab,objindex,iminfo = initialize_catalogs(iminfo,mastertab)

    """

    nimages = len(iminfo)
    
    nobj = len(mastertab)
    objtab = mastertab.copy()
    objtab['ra'].unit = None   # don't want any units
    objtab['dec'].unit = None    
    objtab['objid'] = 0
    objtab['objid'] = np.arange(nobj)+1
    objtab['cenra0'] = objtab['ra'].copy()  # initial coordinates
    objtab['cendec0'] = objtab['dec'].copy()
    objtab['cenra'] = np.asarray(objtab['ra'], dtype=float)
    objtab['cendec'] = np.asarray(objtab['dec'], dtype=float)
    objtab['cenpmra'] = 0.0
    objtab['cenpmdec'] = 0.0
    objtab['nmeas'] = 0
    objtab['converged'] = False
    objtab['niter'] = 0
    objtab['pm_fitted'] = False
    objtab['chisq'] = np.nan
    
    # Initial master list coordinates
    coo0 = SkyCoord(ra=objtab['cenra']*u.deg,dec=objtab['cendec']*u.deg,frame='icrs')
    
    # Get overlap and measurement indices for the images
    meascount = 0
    for i in range(nimages):
        isin = coo0.contained_by(iminfo[i]['wcs'])
        iminfo[i]['startmeas'] = meascount
        iminfo[i]['nmeas'] = np.sum(isin)
        meascount += iminfo[i]['nmeas']
        if verbose:
            print('Image {:d} - {:d} stars overlap'.format(i+1,np.sum(isin)))
        
    # Initialize the measurement table
    dt = [('objid',int),('objindex',int),('imindex',int),('jd',float),
          ('ra',float),('dec',float),('x',float),('y',float),('amp',float),
          ('amp_error',float),('flux',float),('fluxerr',float),('damp',float),('dx',float),
          ('dxerr',float),('dy',float),('dyerr',float),('dra',float),
          ('ddec',float),('sky',float),('chisq',float),('npix',int),('converged',bool)]
    nmeas = np.sum([f['nmeas'] for f in iminfo])
    #nmeas = np.sum(iminfo['nmeas'])
    meastab = Table(np.zeros(nmeas,dtype=np.dtype(dt)))
    meascount = 0
    for i in range(nimages):
        contained = coo0.contained_by(iminfo[i]['wcs'])
        isin, = np.where(contained)
        nisin = len(isin)
        objtab['nmeas'][isin] += 1 
        if nisin > 0:
            meastab['objid'][meascount:meascount+nisin] = objtab['objid'][isin]
            meastab['objindex'][meascount:meascount+nisin] = isin
            meastab['imindex'][meascount:meascount+nisin] = i
            meastab['jd'][meascount:meascount+nisin] = iminfo[i]['jd']
            meascount += nisin

    # Create object index into measurement table
    objindex = nobj*[[]]  # initialize index with empty list for each object
    if not len(meastab):
        return objtab, meastab, objindex, iminfo
    oindex = utils.create_index(meastab['objindex'])
    for i in range(len(oindex['value'])):
        ind = oindex['index'][oindex['lo'][i]:oindex['hi'][i]+1]
        objindex[oindex['value'][i]] = ind    # value is the index in objtab

    return objtab,meastab,objindex,iminfo


def solveone(psf,im,cat,method='qr',bounds=None,fitradius=None,
             recenter=True,absolute=False,verbose=False):
    """
    Fit the flux and offsets in coordinates for one source.
    
    Parameters
    ----------
    psf : PSF object
       The PSF object for the image.
    im : CCDData object
       Image to use for fitting.
    cat : table
       Initial parameters.  Should at minimum have 'x' and 'y'.
    method : str, optional
       Method to use for solving the non-linear least squares problem: "cholesky",
         "qr", "svd", and "curve_fit".  Default is "qr".
    bounds : list, optional
       Input lower and upper bounds/constraints on the fitting parameters (tuple of two
         lists (e.g., ([amp_lo,x_low,y_low],[amp_hi,x_hi,y_hi])).
    fitradius : float, optional
       Fitting radius in pixels.  Default is to use the PSF FWHM.
    recenter : boolean, optional
       Allow the centroids to be fit.  Default is True.
    absolute : boolean, optional
       Input and output coordinates are in "absolute" values using the image bounding box.
         Default is False, everything is relative.
    verbose : boolean, optional
       Verbose output to the screen.  Default is False.

    Returns
    -------
    newamp : float
       New amplitude.
    newamp_error : float
       Uncertainty in newamp.
    deltax : float
       The offset in x coordinate.
    deltay : float
       The offset in y coordinate.
    chisq : float
       Chi-squared of the fit.
    npix : float
       Number of pixels being fitted.

    Example
    -------
    
    newamp,newamp_error,deltax,deltay,chisq,npix = solveone(psf,im,pars)

    """
    
    method = str(method).lower()
  
    # Image offset for absolute X/Y coordinates
    if absolute:
        imx0 = im.bbox.xrange[0]
        imy0 = im.bbox.yrange[0]

    xc = cat['x'][0]
    yc = cat['y'][0]
    if absolute:  # offset
        xc -= imx0
        yc -= imy0
        if bounds is not None:
            bounds[0][1] -= imx0  # lower
            bounds[0][2] -= imy0
            bounds[1][1] -= imx0  # upper
            bounds[1][2] -= imy0
    if fitradius is None:
        fitradius = np.maximum(psf.fwhm(),1)
    bbox = psf.starbbox((xc,yc),im.shape,fitradius)
    X,Y = psf.bbox2xy(bbox)

    # Get subimage of pixels to fit
    # xc/yc might be offset
    flux = im.data[bbox.slices]
    err = im.error[bbox.slices]
    wt = 1.0/np.maximum(err,1)**2  # weights
    skyim = im.sky[bbox.slices]

    table_psf = psf if isinstance(psf, models.PSFEmpirical) else psf.lookup
    spatial = isinstance(table_psf, models.PSFEmpirical) and table_psf.order == 1
    if not spatial:
        xc -= bbox.ixmin
        yc -= bbox.iymin
        X -= bbox.ixmin
        Y -= bbox.iymin
        if bounds is not None:
            bounds[0][1] -= bbox.ixmin
            bounds[0][2] -= bbox.iymin
            bounds[1][1] -= bbox.ixmin
            bounds[1][2] -= bbox.iymin

    xdata = np.vstack((X.ravel(), Y.ravel()))        
    #sky = np.median(skyim)
    sky = 0.0
    if 'amp' in cat.colnames:
        amp = cat['amp'][0]
        if amp==0:
            amp = 1.0
    else:
        #amp = flux[int(np.round(yc)),int(np.round(xc))]-sky   # python images are (Y,X)
        #amp = np.maximum(amp,1)  # make sure it's not negative
        amp = 1.0
        
    initpar = [amp,xc,yc,sky]
    
    # Make bounds
    if bounds is None:
        bounds = psf.mkbounds(initpar, flux.shape)
        if spatial:
            bounds[0][1:3] += [bbox.ixmin, bbox.iymin]
            bounds[1][1:3] += [bbox.ixmin, bbox.iymin]
    # Not fitting centroids
    if recenter==False:
        bounds[0][1] = initpar[1]-1e-7
        bounds[0][2] = initpar[2]-1e-7
        bounds[1][1] = initpar[1]+1e-7
        bounds[1][2] = initpar[2]+1e-7
    # Never fitting sky
    bounds[0][3] = -1e-7
    bounds[1][3] = 1e-7    

    maxsteps = psf.steps(initpar,bounds,star=True)  # maximum steps

    # Only fit amplitude, no recenter
    if recenter==False:
        m = psf.model(xdata,*initpar)
        f = flux.ravel()
        #e = err.ravel()
        #res = np.linalg.lstsq(np.atleast_2d(m).T,f)
        res = optimize.nnls(np.atleast_2d(m).T,f)   # this is slightly faster than np.linalg.lstsq()
        newamp = res[0][0]        
        #newamp = dln.wtslope(m,f,e)  # less accurate, but fast
        newpar = [newamp*initpar[0], initpar[1], initpar[2], 0.0]
        
    # Fit amplitude and get centroid correction terms:
    else:
        # Use Cholesky, QR or SVD to solve linear system of equations
        m,jac = psf.jac(xdata,*initpar,retmodel=True)
        dy = flux.ravel()-m.ravel()
        # Solve Jacobian
        dbeta = lsq.jac_solve(jac,dy,method=method,weight=wt.ravel())
        dbeta[~np.isfinite(dbeta)] = 0.0  # deal with NaNs
    
        # Perform line search
        alpha,new_dbeta = psf.linesearch(xdata,initpar,dbeta,flux,wt,m,jac) #,allpars=allpars)

        # Update parameters
        oldpar = initpar.copy()
        # limit the steps to the maximum step sizes and boundaries
        newpar = psf.newpars(initpar,new_dbeta,bounds,maxsteps)                

    
    # Output values
    newamp = np.maximum(newpar[0], 0)  # amp cannot be negative
    deltax = newpar[1]-initpar[1]
    deltay = newpar[2]-initpar[2]

    # Model with only the new flux
    newm = psf.model(xdata,*[newamp,initpar[1],initpar[2],0.0])
    newdy = flux.ravel()-newm.ravel()
    chisq = np.sum(newdy**2 * wt.ravel())/len(newdy)
    npix = len(newdy)
    
    # Calculate uncertainties
    dy = flux.ravel()-newm.ravel()    
    if recenter==False:
        # The fixed-position model is linear in amplitude, including at zero.
        jac = np.atleast_2d(m.ravel() / initpar[0]).T
        cov = lsq.jac_covariance(jac,dy,wt.ravel())
        perror = np.sqrt(np.diag(cov))
        newamp_error = perror[0]
    else:
        cov = lsq.jac_covariance(jac,dy,wt.ravel())
        perror = np.sqrt(np.diag(cov))
        newamp_error = perror[0]
    
    #import pdb; pdb.set_trace()
    
    #if recenter:
    #    import pdb; pdb.set_trace()
    
    return newamp,newamp_error,deltax,deltay,chisq,npix


def _solve_native(psf, resid, meastab, fitradius, recenter, old_positions=None):
    data = resid.data
    if data.dtype == np.float64:
        kernel = forced_recenter_f64 if recenter else forced_amplitudes_f64
    elif data.dtype == np.float32:
        kernel = forced_recenter_f32 if recenter else forced_amplitudes_f32
    else:
        return None
    native = groupfit_cpp.native_psf(psf, forced_bilinear_lookup)
    if (kernel is None or native is None
            or (old_positions is not None and not forced_bilinear_lookup)
            or not data.flags.writeable or getattr(resid, '_error', None) is None
            or getattr(resid, '_sky', None) is None):
        return None
    if not {'amp', 'x', 'y', 'sky', 'converged', 'dx', 'dy', 'amp_error',
            'chisq', 'npix'}.issubset(meastab.colnames):
        return None
    if meastab['amp'].dtype != np.float64 or any(
        np.ma.isMaskedArray(meastab[name]) for name in ('amp', 'x', 'y', 'converged')
    ):
        return None

    stars = np.flatnonzero(~np.asarray(meastab['converged'], dtype=bool))
    out = meastab.copy()
    if not stars.size:
        return out, resid
    weights = 1.0 / np.maximum(resid.error, 1)**2
    psf_type, osamp, lookup_args = native
    if old_positions is not None or len(lookup_args) > 4:
        coarse = lookup_args[:4] or (np.empty(0), 0, 0, 0.0)
        previous = np.empty(0) if old_positions is None else old_positions
        lookup_args = (*coarse, previous, *lookup_args[4:])
    fitted = kernel(
        data, weights, meastab['x'], meastab['y'], meastab['amp'], stars,
        fitradius, psf_type, psf.params, psf.radius, osamp,
        *lookup_args,
    )
    if fitted is None:
        return None
    updated, results = fitted
    for index, name in enumerate(('amp', 'amp_error', 'chisq', 'npix')):
        out[name][stars] = results[:, index]
    out['dx'][stars] = results[:, 4] if recenter else 0.0
    out['dy'][stars] = results[:, 5] if recenter else 0.0
    data[:] = updated
    psf.niter += (3 if recenter else 2) * len(stars)
    return out, resid


def solve(psf,resid,meastab,fitradius=None,recenter=True,verbose=False):
    """
    Solve for the flux and find corrections for x and y.

    Parameters
    ----------
    psf : psf model
       The image PSF model.
    resid : image
       Residual image with initial estimate of star models subtracted.
    meastab : table
       Table of stars to fit.
    fitradius : float, optional
       The fitting radius in pixels.  The default is 0.5*psf.fwhm().
    recenter : boolean, optional
       Allow the centroids to be fit.  Default is True.
    verbose : bool, optional
       Verbose output to the screen.  Default is False.

    Returns
    -------
    out : table
       Table of results

    Example
    -------

    out = solve(psf,resid,meastab)

    """

    if fitradius is None:
        fitradius = 0.5*psf.fwhm()
    
    if np.isfinite(fitradius) and fitradius >= 0:
        native = _solve_native(psf, resid, meastab, fitradius, recenter)
        if native is not None:
            return native

    nmeas = len(meastab)
    out = meastab.copy()

    # Loop over the stars
    for i in range(nmeas):

        # Only fit stars that have not converged yet
        if meastab['converged'][i]==False:
        
            star = meastab[i:i+1]
            # Add the previous best-fit model back in to the image
            #  this will be skipped on the first iterations since all amps are zero
            if meastab['amp'][i] > 0:
                # nocopy=True will change in place
                _ = psf.add(resid.data,star,nocopy=True)

            # Solve single flux
            newamp,newamp_error,dx,dy,chisq,npix = solveone(psf,resid,star,fitradius=fitradius,recenter=recenter)
            
            # Save the results
            out['amp'][i] = newamp
            out['amp_error'][i] = newamp_error            
            out['dx'][i] = dx
            out['dy'][i] = dy
            out['chisq'][i] = chisq
            out['npix'][i] = npix
        
            # Immediately subtract the new model
            #  nocopy=True will change in place
            _ = psf.sub(resid.data,out[i:i+1],nocopy=True)

            #print(i,newamp,dx,dy)
            
        #import pdb; pdb.set_trace()
        
    return out,resid


def update_object(objtab, meastab, objindex, refepoch, fitpm=False,
                  minfitpm=3, mindeltat=365.25):
    """Combine image centroid corrections in the reference sky tangent plane."""
    for i, indices in enumerate(objindex):
        meas = meastab[indices]
        valid = ((meas['npix'] > 0) & (meas['amp'] > 0)
                 & np.isfinite(meas['dra']) & np.isfinite(meas['ddec'])
                 & np.isfinite(meas['amp_error']) & (meas['amp_error'] > 0))
        meas = meas[valid]
        if not len(meas):
            continue

        objtab['chisq'][i] = np.mean(meas['chisq'])
        years = (meas['jd'] - refepoch.jd) / 365.25
        origin = SkyCoord(objtab['cenra'][i], objtab['cendec'][i], unit='deg')
        revised = SkyCoord(meas['ra'] + meas['dra'], meas['dec'] + meas['ddec'],
                           unit='deg')
        east, north = origin.spherical_offsets_to(revised)
        offsets = np.column_stack((east.mas, north.mas))
        # Flux S/N approximates centroid precision for similar PSFs.
        weight = np.clip(meas['amp'] / meas['amp_error'], 1.0, 1e4)**2
        use_motion = (fitpm and len(np.unique(meas['jd'])) >= minfitpm
                      and np.ptp(meas['jd']) >= mindeltat)
        if use_motion:
            design = np.column_stack((np.ones(len(years)), years))
            scale = np.sqrt(weight)
            position, motion = np.linalg.lstsq(
                design * scale[:, None], offsets * scale[:, None], rcond=None
            )[0]
        else:
            position = np.average(offsets, weights=weight, axis=0)
            motion = (0.0, 0.0)

        center = origin.spherical_offsets_by(position[0] * u.mas, position[1] * u.mas)
        objtab['cenra'][i] = center.ra.deg
        objtab['cendec'][i] = center.dec.deg
        objtab['cenpmra'][i], objtab['cenpmdec'][i] = motion
        objtab['pm_fitted'][i] = use_motion
    return objtab


def make_magnitudes(meastab,iminfo,zeropoint=25.0):
    """
    Create measurement magnitudes corrected for exposure time.

    Parameters
    ----------
    meastab : table
       Catalog of individual measurements.  This should contain the
        final fluxes.
    iminfo : list
       List of structures with information on the images including
         exposure times and filter names.
    zeropoint : float, optional
       The zero-point to add to the magnitudes.  Default is 25.0.

    Returns
    -------
    meastab : table
       Catalog of individual measurements.  This will contain a new
        "mag" and "mag_error" magnitude columns.

    Example
    -------

    meastab = make_magnitudes(meastab,iminfo)
    
    """

    # Add the new "mag" column
    meastab['mag'] = 0.0
    meastab['magerr'] = 0.0    
    
    # Loop over the images
    nimages = len(iminfo)
    for i in range(nimages):
        exptime = iminfo[i]['exptime']
        msbeg = iminfo[i]['startmeas']
        msend = msbeg + iminfo[i]['nmeas']
        flux = meastab[msbeg:msend]['flux']
        mag = -2.5*np.log10(np.maximum(flux,1e-10))+zeropoint
        mag += 2.5*np.log10(exptime)
        flux_error = meastab[msbeg:msend]['fluxerr']
        mag_error = np.full(len(flux), np.inf)
        np.divide((2.5 / np.log(10)) * flux_error, flux, out=mag_error,
                  where=(flux > 0) & (flux_error > 0))
        meastab['mag'][msbeg:msend] = mag
        meastab['magerr'][msbeg:msend] = mag_error        

    return meastab

def compute_image_coordinates(objtab,wcs,imtime,refepoch):
    """
    Compute ra/dec and x/y coordinates for a given image.
    This takes the epoch of the image and proper motion into account.

    Parameters
    ----------
    objtab : astropy table
       Object table.  Must contain cenra, cendec, cenpmra, cenpmdec columns.
    wcs : astropy WCS object
       WCS object of the image.
    imtime : astropy Time object
       Time object for the epoch the image was taken.
    refepoch : astropy Time object
       The reference epoch for the objtab cenra/cendec coordinates.

    Returns
    -------
    ra : numpy array
       Right Ascension coordinates for the objects at the image epoch.
    dec : numpy array
       Declination coordinates for the objects at the image epoch.
    x : numpy array
       Image pixel X coordinates.
    y : numpy array
       Image pixel Y coordinates.

    Example
    -------

    ra,dec,x,y = compute_image_coordinates(objtab,wcs,imtime,refepoch)

    """

    years = (imtime.jd - refepoch.jd) / 365.25
    center = SkyCoord(objtab['cenra'], objtab['cendec'], unit='deg')
    position = center.spherical_offsets_by(
        np.asarray(objtab['cenpmra']) * years * u.mas,
        np.asarray(objtab['cenpmdec']) * years * u.mas,
    )
    ra, dec = position.ra.deg, position.dec.deg
    x, y = wcs.world_to_pixel(position)

    return ra,dec,x,y
    
def average_photometry(objtab,meastab,objindex,iminfo):
    """
    Average photometry in each filter for unique objects

    Parameters
    ----------
    objtab : table
       Catalog of unique objects.
    meastab : table
       Catalog of individual measurements.  This should contain the
        final fluxes and "mag" from make_magnitudes().
    objindex : list
       List of measurement indices for each object.
    iminfo : list
       List of structures with information on the images including
         exposure times and filter names.

    Returns
    -------
    objtab : table
       Catalog of unique objects with photometry updated.

    Example
    -------

    objtab = average_photometry(objtab,meastab,objindex)

    """

    # Get unique filters
    imfilters = [f['filter'] for f in iminfo]
    imfilters = ['_'.join(f.split()) for f in imfilters]  # replace any spaces with underscores
    ufilters = np.unique(imfilters)
    nufilt = len(ufilters)
    
    # Add average photometry columns to the object table
    for f in ufilters:
        objtab[f+'mag'] = np.nan
        objtab[f+'magerr'] = np.nan        
        objtab['ndet'+f] = 0

    # Image loop
    nobj = len(objtab)
    totalwt = np.zeros((nobj,nufilt),float)
    totalfluxwt = np.zeros((nobj,nufilt),float)    
    ndet = np.zeros((nobj,nufilt),int)
    nimages = len(iminfo)
    for i in range(nimages):
        filt = iminfo[i]['filter']
        ufiltind = np.where(ufilters==filt)[0][0]
        # Get the measurements for this image
        msbeg = iminfo[i]['startmeas']
        msend = msbeg + iminfo[i]['nmeas']
        meas1 = meastab[msbeg:msend]
        usable = np.isfinite(meas1['magerr'])
        meas1 = meas1[usable]
        # Add up the flux for this filter for all usable measurements
        #   meastab has "objid" which we can use as an index into objtab and totalwt/totalfluxwt/ndet
        totalwt[meas1['objid']-1,ufiltind] += 1.0/meas1['magerr']**2
        totalfluxwt[meas1['objid']-1,ufiltind] += 2.5118864**meas1['mag'] * (1.0/meas1['magerr']**2)
        ndet[meas1['objid']-1,ufiltind] += 1

    # Now average the photometry in each unique filter
    for i,f in enumerate(ufilters):
        ind, = np.where(ndet[:,i] > 0)
        objtab['ndet'+f] = ndet[:,i]
        if len(ind)>0:
            newflux = totalfluxwt[ind,i]/totalwt[ind,i]
            newmag = 2.5*np.log10(newflux) 
            newerr = np.sqrt(1.0/totalwt[ind,i])
            objtab[f+'mag'][ind] = newmag
            objtab[f+'magerr'][ind] = newerr

    return objtab

def _fit_exposure(info, statefile, objects, measurements, refepoch, recenter):
    """Update one residual image and record independent centroid corrections."""
    if not len(measurements):
        return
    psf, wcs = info['psf'], info['wcs']
    if statefile.exists():
        with statefile.open('rb') as state:
            residual = pickle.load(state)
    else:
        residual = CCDData.read(info['file'])
        _ = residual.error
        residual.data[:] -= residual.sky

    epoch = Time(info['jd'], format='jd')
    ra, dec, x, y = compute_image_coordinates(objects, wcs, epoch, refepoch)
    old_positions = np.column_stack((measurements['x'], measurements['y']))
    proposed = measurements.copy()
    proposed['x'][:], proposed['y'][:] = x, y
    # Cache the fitting radius per exposure. Empirical FWHM requires evaluating
    # the PSF stamp and tracing its half-maximum contour.
    if 'fitradius' not in info:
        info['fitradius'] = 0.5 * psf.fwhm()
    fitradius = info['fitradius']
    native = _solve_native(psf, residual, proposed, fitradius, recenter, old_positions)
    if native is not None:
        result, residual = native
    else:
        ny, nx = residual.shape
        inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        moved = ((measurements['amp'] > 0)
                 & ((measurements['x'] != x) | (measurements['y'] != y)))
        if np.any(moved):
            psf.add(residual.data, measurements[moved], nocopy=True)
        active_moved = moved & inside
        if np.any(active_moved):
            psf.sub(residual.data, proposed[active_moved], nocopy=True)
        result = proposed
        for name in ('amp', 'amp_error', 'dx', 'dy', 'chisq', 'npix'):
            result[name][~inside] = 0
        if np.any(inside):
            active, residual = solve(psf, residual, proposed[inside],
                                     fitradius=fitradius, recenter=recenter)
            result[inside] = active
    measurements['ra'][:], measurements['dec'][:] = ra, dec
    measurements['x'][:], measurements['y'][:] = x, y
    measurements['damp'][:] = result['amp'] - measurements['amp']
    for name in ('amp', 'amp_error', 'dx', 'dy', 'chisq', 'npix'):
        measurements[name][:] = result[name]
    revised = wcs.pixel_to_world(x + result['dx'], y + result['dy'])
    measurements['dra'][:] = (revised.ra.deg - ra + 180.0) % 360.0 - 180.0
    measurements['ddec'][:] = revised.dec.deg - dec
    with statefile.open('wb') as state:
        pickle.dump(residual, state, protocol=pickle.HIGHEST_PROTOCOL)


def forced(files, mastertab=None, fitpm=True, refepoch=None, maxiter=50,
           verbose=True, *, minfitpm=3, mindeltat=365.25,
           position_tolerance=0.001, flux_tolerance=0.001):
    """Fit shared sky positions and independent fluxes across FITS exposures.

    With fitpm=True, fit linear tangential proper motion for sources measured
    at minfitpm or more distinct epochs spanning mindeltat days. The default
    reference epoch is the mean observation date. Position convergence is
    measured in arcseconds across the observing span. Flux convergence is
    measured relative to amplitude or its uncertainty, whichever is larger.

    Returns the source catalog and the per-exposure measurement table.
    """
    if maxiter < 1 or minfitpm < 2 or not np.isfinite(mindeltat) or mindeltat < 0:
        raise ValueError('maxiter must be positive, minfitpm >= 2 and mindeltat >= 0')
    if not (0 < position_tolerance < np.inf and 0 < flux_tolerance < np.inf):
        raise ValueError('position_tolerance and flux_tolerance must be positive and finite')
    iminfo = getimageinfo([os.fspath(file) for file in files], verbose=verbose)
    if not iminfo:
        raise ValueError('No images with companion Prometheus files to process')
    if mastertab is None:
        mastertab = makemastertab(iminfo)
    elif isinstance(mastertab, (str, os.PathLike)):
        mastertab = Table.read(mastertab)
    mastertab = mastertab.copy()
    mastertab.rename_columns(mastertab.colnames, [name.lower() for name in mastertab.colnames])
    if not {'ra', 'dec'}.issubset(mastertab.colnames):
        raise ValueError('ra and dec columns must exist in mastertab')
    objects, measurements, indices, iminfo = initialize_catalogs(iminfo, mastertab, verbose=verbose)
    dates = np.array([info['jd'] for info in iminfo])
    if refepoch is None:
        refepoch = Time(dates.mean(), format='jd')
    elif not isinstance(refepoch, Time) or not refepoch.isscalar:
        raise ValueError('refepoch must be a scalar astropy Time object')
    objects.meta['refepoch_jd'] = float(refepoch.jd)
    span = np.max(np.abs(dates - refepoch.jd)) / 365.25

    settled = False
    with TemporaryDirectory(prefix='prometheus-forced-') as directory:
        for iteration in range(maxiter + 2):
            final = iteration > maxiter or settled
            for i, info in enumerate(iminfo):
                start = info['startmeas']
                rows = measurements[start:start + info['nmeas']]
                _fit_exposure(info, Path(directory) / f'{i}.pickle',
                              objects[rows['objindex']], rows, refepoch,
                              recenter=iteration > 0 and not final)
            if final:
                break
            if iteration == 0:
                continue

            previous = objects.copy()
            update_object(objects, measurements, indices, refepoch, fitpm=fitpm,
                          minfitpm=minfitpm, mindeltat=mindeltat)
            old = SkyCoord(previous['cenra'], previous['cendec'], unit='deg')
            new = SkyCoord(objects['cenra'], objects['cendec'], unit='deg')
            motion_change = np.hypot(objects['cenpmra'] - previous['cenpmra'],
                                     objects['cenpmdec'] - previous['cenpmdec'])
            stable = old.separation(new).arcsec + span * motion_change / 1000
            scale = np.maximum(np.maximum(measurements['amp'], measurements['amp_error']), 1)
            bad = np.abs(measurements['damp']) > flux_tolerance * scale
            flux_unstable = np.zeros(len(objects), dtype=bool)
            flux_unstable[measurements['objindex'][bad]] = True
            objects['converged'] = ((stable < position_tolerance) & ~flux_unstable
                                    & np.isfinite(objects['chisq']))
            objects['niter'] = iteration
            settled = np.all(objects['converged'] | ~np.isfinite(objects['chisq']))
            if verbose:
                print(f'Sweep {iteration}: {np.count_nonzero(objects["converged"])} '
                      f'of {len(objects)} sources converged')

    valid = (measurements['npix'] > 0) & np.isfinite(measurements['chisq'])
    ids = measurements['objindex'][valid]
    count = np.bincount(ids, minlength=len(objects))
    chisq = np.bincount(ids, weights=measurements['chisq'][valid], minlength=len(objects))
    objects['chisq'][:] = np.nan
    np.divide(chisq, count, out=objects['chisq'], where=count > 0)
    measurements['converged'] = objects['converged'][measurements['objindex']] & valid
    # Fluxes are derived once, at the final projected source positions.
    for info in iminfo:
        start = info['startmeas']
        rows = measurements[start:start + info['nmeas']]
        measured = rows['npix'] > 0
        normalization = info['psf'].flux_scale(rows['x'][measured], rows['y'][measured])
        rows['flux'][measured] = rows['amp'][measured] * normalization
        rows['fluxerr'][measured] = rows['amp_error'][measured] * normalization
    measurements = make_magnitudes(measurements, iminfo)
    return average_photometry(objects, measurements, indices, iminfo), measurements
