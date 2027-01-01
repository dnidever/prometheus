import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.time import Time
from astropy.table import Table
from scipy import optimize
import astropy.units as u
from . import models, groupfit_cpp, leastsquares as lsq, utils, saturated
from .ccddata import CCDData
from ._forced_wcs import build_projection

try:
    from ._models_cpp import forced_amplitudes_f32, forced_amplitudes_f64
except ImportError:
    forced_amplitudes_f32 = forced_amplitudes_f64 = None

try:
    from ._models_cpp import forced_recenter_f32, forced_recenter_f64
except ImportError:
    forced_recenter_f32 = forced_recenter_f64 = None

try:
    from ._models_cpp import forced_recenter_raw_f32, forced_recenter_raw_f64
except ImportError:
    forced_recenter_raw_f32 = forced_recenter_raw_f64 = None

try:
    from ._models_cpp import forced_bilinear_lookup
except ImportError:
    forced_bilinear_lookup = False

_PIXEL_COVARIANCE = ('cov_xx', 'cov_xy', 'cov_yy')
# Internal measurement columns for step_control='source': each visit's
# chi-square with the source at its trial and at its reference (last
# accepted) position, over one box in the same residual image. Removed
# before forced() returns.
_STEP_CHISQ = ('_step_chisq_trial', '_step_chisq_ref')
_SKY_COVARIANCE = ('cov_east_east', 'cov_east_north', 'cov_north_north')
_MAG_PER_LN = 2.5 / np.log(10)
# astrom_flag values in the object table.
ASTROM_FIT = 0             # fitted with the requested weighting
ASTROM_SNR_FALLBACK = 1    # centroid covariances unusable; flux S/N weights used
ASTROM_NOT_UPDATED = 2     # no usable visits; previous position and motion kept
ASTROM_LOW_SNR = 3         # combined S/N below min_astrometric_snr; held at the master position
_ASTROMETRY_ERRORS = ('cenraerr', 'cendecerr', 'cenpmraerr', 'cenpmdecerr')


def _inverse_variance(error):
    """Inverse variance with zero weight for non-positive or non-finite errors."""
    error = np.asarray(error, dtype=float)
    weights = np.zeros(error.shape)
    good = np.isfinite(error) & (error > 0)
    weights[good] = 1.0 / error[good]**2
    return weights


def _covariance_matrix(packed):
    xx, xy, yy = np.asarray(packed).T
    return np.stack((xx, xy, xy, yy), axis=-1).reshape(-1, 2, 2)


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
            # Greedy one-to-one matching, closest pairs first (integer work
            # only), then one vectorized running-mean update of the matched
            # master entries. Scalar SkyCoord operations per pair made this
            # the slowest step for catalogs of ~1e5 sources.
            used = np.zeros(len(master), dtype=bool)
            pairs = []
            for j in np.argsort(separation):
                m, k = source[j], detection[j]
                if used[m] or matched[k]:
                    continue
                used[m] = matched[k] = True
                pairs.append(j)
            if pairs:
                pairs = np.asarray(pairs)
                m, k = source[pairs], detection[pairs]
                n = np.asarray(master['nmeas'][m]) + 1
                east, north = known[m].spherical_offsets_to(observed[k])
                center = known[m].spherical_offsets_by(east / n, north / n)
                master['ra'][m], master['dec'][m] = center.ra.deg, center.dec.deg
                for dest, src in (('amp', 'psfamp'), ('flux', 'psfflux')):
                    master[dest][m] += (np.asarray(cat[src][k]) - np.asarray(master[dest][m])) / n
                master['nmeas'][m] = n
        new = np.flatnonzero(~matched)
        if len(new):
            # Unmatched detections become new master entries (one vstack
            # instead of one add_row per source).
            from astropy.table import vstack
            add = Table({'ra': observed.ra.deg[new], 'dec': observed.dec.deg[new],
                         'amp': np.asarray(cat['psfamp'], dtype=float)[new],
                         'flux': np.asarray(cat['psfflux'], dtype=float)[new],
                         'nmeas': np.ones(len(new), dtype=int)})
            master = vstack([master, add]) if len(master) else add
    if mindet is not None:
        master = master[master['nmeas'] >= mindet]
    master['objid'] = np.arange(1, len(master) + 1)
    return master


def joint_master(files, *, verbose=True, **options):
    """Detect a master catalog on native pixels from FITS files and companion PSFs.

    Set measure_shapes=True to report the FWHM axes and position angle
    measured at each joint-map peak. See the forced-photometry guide for
    detection options and flux calibration.
    """
    from ._joint_detection import build_master

    images = getimageinfo([os.fspath(file) for file in files], verbose=verbose)
    return build_master(images, makemastertab, **options)


def initialize_catalogs(iminfo,mastertab,verbose=True):
    """
    Initialize the object and measurement array.

    Parameters
    ----------
    iminfo : list
       List of information on the image files.
    mastertab : table
       Master list of sources, with ``ra`` and ``dec`` (deg). Optional
       ``pmra`` and ``pmdec`` columns (mas/yr, east and north) give each
       source's starting proper motion; missing or non-finite values start
       at zero.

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
    # Starting proper motions: from the master table if given, else zero.
    for column, name in (('pmra', 'cenpmra'), ('pmdec', 'cenpmdec')):
        start = (np.asarray(mastertab[column], dtype=float) if column in mastertab.colnames
                 else np.zeros(nobj))
        objtab[name] = np.where(np.isfinite(start), start, 0.0)
    objtab['nmeas'] = 0
    objtab['converged'] = False
    objtab['niter'] = 0
    objtab['pm_fitted'] = False
    # Astrometric uncertainties (east/north): mas at refepoch and mas/yr.
    for name in _ASTROMETRY_ERRORS:
        objtab[name] = np.nan
    objtab['astrom_rchisq'] = np.nan
    objtab['astrom_ndof'] = 0
    objtab['astrom_flag'] = ASTROM_NOT_UPDATED
    objtab['astrom_nclip'] = 0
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
          ('ddec',float),('visit_ra',float),('visit_dec',float),('sky',float),('chisq',float),
          ('npix',int),('converged',bool),('astrom_used',bool)]
    dt.extend((name, float) for name in (*_PIXEL_COVARIANCE, *_SKY_COVARIANCE))
    nmeas = np.sum([f['nmeas'] for f in iminfo])
    #nmeas = np.sum(iminfo['nmeas'])
    meastab = Table(np.zeros(nmeas,dtype=np.dtype(dt)))
    for name in (*_PIXEL_COVARIANCE, *_SKY_COVARIANCE, "dxerr", "dyerr",
                 "visit_ra", "visit_dec"):
        meastab[name][:] = np.nan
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
             recenter=True,absolute=False,verbose=False, *, centroid_covariance=False):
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
    weights = getattr(im, "_forced_weights", None)
    if weights is None:
        wt = _inverse_variance(im.error[bbox.slices])
    else:
        wt = weights[bbox.slices]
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
        # Weighted, so that zero-weight (masked) pixels do not pull the flux.
        root = np.sqrt(wt.ravel())
        res = optimize.nnls(np.atleast_2d(m.ravel()*root).T,f*root)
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
    
    result = newamp,newamp_error,deltax,deltay,chisq,npix
    if centroid_covariance:
        pixel_covariance = np.full(3, np.nan)
        if recenter:
            normal = jac.T @ (wt.ravel()[:, None] * jac)
            try:
                inverse = np.linalg.inv(normal)
                pixel_covariance[:] = inverse[1, 1], inverse[1, 2], inverse[2, 2]
            except np.linalg.LinAlgError:
                pass
        return (*result, pixel_covariance)
    return result


def _solve_native(psf, resid, meastab, fitradius, recenter, old_positions=None,
                  raw_steps=False, references=None):
    data = resid.data
    if recenter and raw_steps:
        kernels = (forced_recenter_raw_f64, forced_recenter_raw_f32)
    elif recenter:
        kernels = (forced_recenter_f64, forced_recenter_f32)
    else:
        kernels = (forced_amplitudes_f64, forced_amplitudes_f32)
    if data.dtype == np.float64:
        kernel = kernels[0]
    elif data.dtype == np.float32:
        kernel = kernels[1]
    else:
        return None
    native = groupfit_cpp.native_psf(psf, forced_bilinear_lookup)
    weights = getattr(resid, '_forced_weights', None)
    if (kernel is None or native is None
            or (old_positions is not None and not forced_bilinear_lookup)
            or not data.flags.writeable
            or (weights is None and getattr(resid, '_error', None) is None)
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
    # A scalar radius or one radius per row (saturated stars fit their wings
    # with a larger radius). Rows are fit in groups of equal radius.
    radius = np.broadcast_to(np.asarray(fitradius, dtype=float), (len(meastab),))
    # The kernel gives up on the whole exposure if any listed star is off the
    # image (when not relocating), has an invalid amplitude, or has too small
    # a fitting box. Such stars are common at crop edges with a multi-image
    # master list; give them empty measurements here, as the Python path
    # does, so the rest of the exposure keeps the native solver.
    if stars.size:
        ny, nx = data.shape
        sx = np.asarray(meastab['x'], dtype=float)[stars]
        sy = np.asarray(meastab['y'], dtype=float)[stars]
        samp = np.asarray(meastab['amp'], dtype=float)[stars]
        inside = (sx >= 0) & (sx < nx) & (sy >= 0) & (sy < ny)
        sr = radius[stars]
        with np.errstate(invalid='ignore'):
            fx0 = np.maximum(np.floor(sx - sr), 0)
            fx1 = np.minimum(np.ceil(sx + sr + 1), nx)
            fy0 = np.maximum(np.floor(sy - sr), 0)
            fy1 = np.minimum(np.ceil(sy + sr + 1), ny)
        npix = (fx1 - fx0) * (fy1 - fy0)
        boxok = npix > (4 if recenter else 1)
        if recenter:
            boxok &= ((fx1 - fx0) >= 2) & ((fy1 - fy0) >= 2)
        validamp = np.isfinite(samp) & (samp >= 0)
        if old_positions is not None:
            # Relocation restores every old model itself and zeroes stars
            # that land off the image; only skip stars it cannot handle.
            usable = validamp & (~inside | boxok)
        else:
            usable = inside & validamp & boxok
        # Off-image stars (no relocation) get an empty measurement, as in
        # the Python path. Others keep their current amplitude and model
        # for this sweep (no step).
        offimage = stars[~usable & ~inside]
        skipped = stars[~usable & inside]
        for name in ('amp', 'amp_error', 'dx', 'dy', 'chisq', 'npix'):
            out[name][offimage] = 0
        for name in ('dx', 'dy'):
            out[name][skipped] = 0
        bad = skipped[~np.isfinite(np.asarray(out['amp'], dtype=float)[skipped])]
        out['amp'][bad] = 0
        for name in _PIXEL_COVARIANCE:
            if name in out.colnames:
                out[name][stars[~usable]] = np.nan
        stars = stars[usable]
    if not stars.size:
        return out, resid
    if weights is None:
        weights = _inverse_variance(resid.error)
    psf_type, osamp, lookup_args = native
    if old_positions is not None or len(lookup_args) > 4:
        coarse = lookup_args[:4] or (np.empty(0), 0, 0, 0.0)
        previous = np.empty(0) if old_positions is None else old_positions
        lookup_args = (*coarse, previous, *lookup_args[4:])
    extra = {}
    if recenter and raw_steps and references is not None:
        extra = dict(reference_x=np.ascontiguousarray(references[:, 0], dtype=float),
                     reference_y=np.ascontiguousarray(references[:, 1], dtype=float))
    groups = np.unique(radius[stars])
    if len(groups) == 1:
        fitted = kernel(
            data, weights, meastab['x'], meastab['y'], meastab['amp'], stars,
            float(groups[0]), psf_type, psf.params, psf.radius, osamp,
            *lookup_args, **extra
        )
        if fitted is None:
            return None
        updated, results = fitted
    else:
        # One kernel call per radius. The first call relocates every model
        # from its old to its new position; later calls get "old" positions
        # equal to the new ones, so nothing is moved twice. Each call starts
        # from the previous call's residual.
        updated = data
        results = None
        call_args = lookup_args
        for k, value in enumerate(groups):
            members = stars[radius[stars] == value]
            fitted = kernel(
                updated, weights, meastab['x'], meastab['y'], meastab['amp'], members,
                float(value), psf_type, psf.params, psf.radius, osamp,
                *call_args, **extra
            )
            if fitted is None:
                return None
            updated, part = fitted
            if results is None:
                results = np.full((len(stars), part.shape[1]), np.nan)
            results[np.searchsorted(stars, members)] = part
            if k == 0 and old_positions is not None:
                same = np.column_stack((np.asarray(meastab['x'], dtype=float),
                                        np.asarray(meastab['y'], dtype=float)))
                call_args = (*lookup_args[:4], np.ascontiguousarray(same), *lookup_args[5:])
    for index, name in enumerate(('amp', 'amp_error', 'chisq', 'npix')):
        out[name][stars] = results[:, index]
    out['dx'][stars] = results[:, 4] if recenter else 0.0
    out['dy'][stars] = results[:, 5] if recenter else 0.0
    if recenter and set(_PIXEL_COVARIANCE).issubset(out.colnames):
        for j, name in enumerate(_PIXEL_COVARIANCE):
            out[name][stars] = results[:, 6 + j] if results.shape[1] >= 9 else np.nan
    if recenter and raw_steps and set(_STEP_CHISQ).issubset(out.colnames) \
            and results.shape[1] >= 11:
        for k, name in enumerate(_STEP_CHISQ):
            out[name][stars] = results[:, 9 + k]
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
    fitradius : float or numpy.ndarray, optional
       The fitting radius in pixels, either one value or one per row of
       ``meastab`` (saturated stars use a larger radius). The default is
       0.5*psf.fwhm().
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
    
    radius = np.broadcast_to(np.asarray(fitradius, dtype=float), (len(meastab),))
    if np.all(np.isfinite(radius) & (radius >= 0)):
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
            covariance = recenter and set(_PIXEL_COVARIANCE).issubset(out.colnames)
            result = solveone(psf, resid, star, fitradius=float(radius[i]), recenter=recenter,
                              centroid_covariance=covariance)
            newamp, newamp_error, dx, dy, chisq, npix = result[:6]
            if covariance:
                for name, value in zip(_PIXEL_COVARIANCE, result[6]):
                    out[name][i] = value
            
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


# Largest |correlation| accepted for a 2x2 centroid covariance. Closer to 1,
# the matrix is numerically singular and its Cholesky factor can fail.
_MAX_CORRELATION = 1 - 1e-8


def _valid_covariance(covariance):
    """True where a 2x2 covariance is finite and safely positive definite.

    Uses the correlation coefficient, which is scale free and avoids the
    overflow of xx*yy for very large variances.
    """
    covariance = np.asarray(covariance, dtype=float)
    xx, xy, yy = covariance[:, 0, 0], covariance[:, 0, 1], covariance[:, 1, 1]
    good = (np.isfinite(covariance).all(axis=(1, 2)) & (xx > 0) & (yy > 0)
            & np.isfinite(np.sqrt(np.abs(xx))) & np.isfinite(np.sqrt(np.abs(yy))))
    # Symmetric input only; _covariance_matrix guarantees this for packed values.
    good &= covariance[:, 1, 0] == xy
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        corr = np.where(good, xy / (np.sqrt(np.where(good, xx, 1.0))
                                    * np.sqrt(np.where(good, yy, 1.0))), np.inf)
    return good & (np.abs(corr) < _MAX_CORRELATION)


def _gls_astrometry(offsets, years, cov, use_motion, prior=None):
    """Generalized least-squares position (and motion) from visit covariances.

    prior, if given, is (offset, sigma): a Gaussian prior on the
    reference-epoch position, centred on offset (east, north, mas) with
    sigma mas on each axis, added as one pseudo-observation. ndof and
    rchisq describe the visits only.

    Returns (position, motion, fit_cov, ndof, rchisq), or None if the
    covariances cannot be factored or the solution is not finite.
    """
    basis = np.broadcast_to(np.eye(2), (len(offsets), 2, 2))
    if use_motion:
        basis = np.concatenate((basis, years[:, None, None] * basis), axis=2)
    try:
        chol = np.linalg.cholesky(cov)
        design = np.linalg.solve(chol, basis).reshape(-1, basis.shape[-1])
        target = np.linalg.solve(chol, offsets[:, :, None]).ravel()
        nvisit_rows = design.shape[0]
        if prior is not None:
            center, sigma = prior
            extra = np.zeros((2, design.shape[1]))
            extra[0, 0] = extra[1, 1] = 1.0 / sigma
            design = np.vstack((design, extra))
            target = np.concatenate((target, np.asarray(center, dtype=float) / sigma))
        fit = np.linalg.lstsq(design, target, rcond=None)[0]
        # Formal GLS covariance from the per-visit centroid covariances.
        # astrom_rchisq reports how well those covariances describe the
        # scatter; multiply the variances by it to get empirical errors.
        fit_cov = np.linalg.pinv(design.T @ design)
    except np.linalg.LinAlgError:
        return None
    if not (np.all(np.isfinite(fit)) and np.all(np.isfinite(np.diag(fit_cov)))):
        return None
    ndof = nvisit_rows - design.shape[1]
    resid = (target - design @ fit)[:nvisit_rows]
    rchisq = (np.sum(resid**2) / ndof) if ndof > 0 else np.nan
    motion = fit[2:] if use_motion else np.zeros(2)
    return fit[:2], motion, fit_cov, ndof, rchisq


def _snr_astrometry(offsets, years, weight, use_motion):
    """Weighted least squares with relative (flux S/N) weights.

    The weights carry no absolute scale, so the covariance is scaled by
    the residual scatter on each axis. Returns None if not finite.
    """
    design = np.ones((len(offsets), 1))
    if use_motion:
        design = np.column_stack((design, years))
    scale = np.sqrt(weight)
    wdesign = design * scale[:, None]
    try:
        coeffs = np.linalg.lstsq(wdesign, offsets * scale[:, None], rcond=None)[0]
        unit_cov = np.linalg.pinv(wdesign.T @ wdesign)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(coeffs)):
        return None
    ndof = 2 * (len(offsets) - design.shape[1])
    resid = (offsets - design @ coeffs) * scale[:, None]
    # Scatter per axis (east, north), since the two can differ.
    axis_rchisq = (np.sum(resid**2, axis=0) / (ndof // 2) if ndof > 0
                   else np.full(2, np.nan))
    # Same model for east and north: interleave to [e, n, mu_e, mu_n].
    fit_cov = np.kron(unit_cov, np.diag(axis_rchisq))
    motion = coeffs[1] if use_motion else np.zeros(2)
    return coeffs[0], motion, fit_cov, ndof, np.mean(axis_rchisq)


def _sky_centroid_covariance(wcs, projection, x, y, dec, covariance):
    """Propagate pixel covariance to east and north on the sky in mas²."""
    sky = np.full_like(covariance, np.nan)
    valid = _valid_covariance(covariance)
    if not valid.any():
        return sky

    def world(px, py):
        if projection is not None and valid.all():
            return projection.to_world(np.column_stack((px, py))).T
        result = wcs.pixel_to_world(px, py)
        return result.ra.deg, result.dec.deg

    x, y, dec = x[valid], y[valid], dec[valid]
    step = 0.01
    axes = []
    for dx, dy in ((step, 0), (0, step)):
        ra1, dec1 = world(x + dx, y + dy)
        ra0, dec0 = world(x - dx, y - dy)
        east = ((ra1 - ra0 + 180) % 360 - 180) * np.cos(np.deg2rad(dec))
        axes.append(np.column_stack((east, dec1 - dec0)) * (3_600_000 / (2 * step)))
    jacobian = np.stack(axes, axis=-1)
    sky[valid] = jacobian @ covariance[valid] @ jacobian.swapaxes(-1, -2)
    return sky


# Median of chi-square with one and two degrees of freedom.
_CHI2_1_MEDIAN = 0.454936423119572
_CHI2_2_MEDIAN = 2 * np.log(2)


def _gls_distances(offsets, years, cov, position, motion):
    """Squared Mahalanobis distance of each visit from the fitted track."""
    resid = offsets - (position + years[:, None] * motion)
    return np.einsum('ki,ki->k', resid, np.linalg.solve(cov, resid[:, :, None])[:, :, 0])


def _snr_distances(offsets, years, weight, position, motion, keep):
    """Squared distance per visit in units of the robust per-axis scatter."""
    resid2 = weight[:, None] * (offsets - (position + years[:, None] * motion))**2
    scale = np.median(resid2[keep], axis=0) / _CHI2_1_MEDIAN
    scale = np.where(scale > 0, scale, 1.0)
    return np.sum(resid2 / scale, axis=1)


def _clipped_astrometry(fit, distances, nrows, clip, min_visits):
    """Run fit(keep) and reject visits beyond clip sigma, iterating.

    fit(keep) returns a result tuple (or None); distances(result, keep)
    returns each visit's squared distance in noise units (2 dof). Rejected
    visits are re-tested on every round, so they can return. The distances
    are divided by their median relative to a chi-square with 2 dof (when
    that is larger than 1), so underestimated covariances do not clip
    good visits. Returns (result, keep).
    """
    keep = np.ones(nrows, dtype=bool)
    result = fit(keep)
    if clip is None or result is None:
        return result, keep
    for _ in range(5):
        d2 = distances(result, keep)
        scale = max(np.median(d2[keep]) / _CHI2_2_MEDIAN, 1.0)
        new_keep = d2 / scale <= clip**2
        if np.count_nonzero(new_keep) < min_visits or np.array_equal(new_keep, keep):
            break
        trial = fit(new_keep)
        if trial is None:
            break
        result, keep = trial, new_keep
    return result, keep


def update_object(objtab, meastab, objindex, refepoch, fitpm=False,
                  minfitpm=3, mindeltat=365.25, weighting="centroid", active=None,
                  astrometric_floor_mas=0.0, astrometry_clip=None, position_prior_mas=None):
    """Combine image centroid corrections in the reference sky tangent plane.

    position_prior_mas, if set, adds a Gaussian prior of that width (mas,
    per axis) pulling the reference-epoch position toward the master
    position (cenra0, cendec0). It applies to the covariance-weighted fit
    only; the S/N fallback has no absolute scale to weigh it against.

    astrometric_floor_mas is added in quadrature to each visit's east and
    north centroid errors (centroid weighting), for per-exposure WCS errors.
    With astrometry_clip set, visits farther than that many sigma from the
    fitted track (2-D distance) are left out of the fit; meastab
    'astrom_used' records the visits kept and objtab 'astrom_nclip' the
    number rejected.
    """
    snr_valid = np.isfinite(meastab['amp_error']) & (meastab['amp_error'] > 0)
    has_covariance = np.zeros(len(meastab), dtype=bool)
    if weighting == 'centroid' and set(_SKY_COVARIANCE).issubset(meastab.colnames):
        cov = _covariance_matrix(np.column_stack([meastab[name] for name in _SKY_COVARIANCE]))
        has_covariance = _valid_covariance(cov)
        if astrometric_floor_mas > 0:
            cov = cov + astrometric_floor_mas**2 * np.eye(2)
    valid = ((meastab['npix'] > 0) & (meastab['amp'] > 0)
             & np.isfinite(meastab['dra']) & np.isfinite(meastab['ddec'])
             & (snr_valid | has_covariance))
    if active is not None:
        valid &= active[meastab['objindex']]
    for name in (*_ASTROMETRY_ERRORS, 'astrom_rchisq'):
        if name not in objtab.colnames:
            objtab[name] = np.nan
    if 'astrom_ndof' not in objtab.colnames:
        objtab['astrom_ndof'] = 0
    if 'astrom_flag' not in objtab.colnames:
        objtab['astrom_flag'] = ASTROM_NOT_UPDATED
    if 'astrom_nclip' not in objtab.colnames:
        objtab['astrom_nclip'] = 0
    if 'astrom_used' not in meastab.colnames:
        meastab['astrom_used'] = False

    def motion_allowed(rows):
        times = dates[rows]
        return bool(fitpm and len(np.unique(times)) >= minfitpm
                    and np.ptp(times) >= mindeltat)

    if not np.any(valid):
        return objtab

    origins = SkyCoord(objtab['cenra'], objtab['cendec'], unit='deg')
    owners = np.asarray(meastab['objindex'][valid])
    revised = SkyCoord(meastab['ra'][valid] + meastab['dra'][valid],
                       meastab['dec'][valid] + meastab['ddec'][valid], unit='deg')
    east, north = origins[owners].spherical_offsets_to(revised)
    prior_offsets = None
    if position_prior_mas is not None:
        masters = SkyCoord(objtab['cenra0'], objtab['cendec0'], unit='deg')
        prior_east, prior_north = origins.spherical_offsets_to(masters)
        prior_offsets = np.column_stack((prior_east.mas, prior_north.mas))
    offsets = np.zeros((len(meastab), 2))
    offsets[valid] = np.column_stack((east.mas, north.mas))
    shift = _apparent_shift(meastab)
    if shift is not None:
        # Measured centroids sit at the apparent (refracted, magnitude-shifted)
        # position; fit the true track.
        offsets[valid] -= shift[valid]
    dates = np.asarray(meastab['jd'])
    years = (dates - refepoch.jd) / 365.25
    # Flux S/N approximates centroid precision for similar PSFs.
    weight = np.zeros(len(meastab))
    use_snr = valid & snr_valid
    weight[use_snr] = np.clip(meastab['amp'][use_snr] / meastab['amp_error'][use_snr], 1.0, 1e4)**2
    chisq = np.asarray(meastab['chisq'])
    positions = np.zeros((len(objtab), 2))
    updated = np.zeros(len(objtab), dtype=bool)
    source_indices = range(len(objindex)) if active is None else np.flatnonzero(active)
    for i in source_indices:
        indices = objindex[i]
        indices = np.asarray(indices, dtype=int)
        indices = indices[valid[indices]]
        if indices.size:
            objtab['chisq'][i] = np.mean(chisq[indices])
        measured = indices[has_covariance[indices]]
        snr_indices = indices[use_snr[indices]]
        meastab['astrom_used'][np.asarray(objindex[i], dtype=int)] = False
        result = None
        flag = ASTROM_FIT
        used = indices[:0]
        if measured.size:
            rows = measured

            prior = (None if prior_offsets is None
                     else (prior_offsets[i], position_prior_mas))

            def gls(keep, rows=rows, prior=prior):
                return _gls_astrometry(offsets[rows[keep]], years[rows[keep]],
                                       cov[rows[keep]], motion_allowed(rows[keep]), prior)

            def gls_d2(result, keep, rows=rows):
                return _gls_distances(offsets[rows], years[rows], cov[rows], *result[:2])

            result, keep = _clipped_astrometry(gls, gls_d2, rows.size, astrometry_clip, 3)
            used = rows[keep]
        if result is None and snr_indices.size:
            # No usable centroid covariance (or it could not be factored):
            # fall back to flux S/N weights for this source.
            if weighting == 'centroid':
                flag = ASTROM_SNR_FALLBACK
            rows = snr_indices

            def snr(keep, rows=rows):
                return _snr_astrometry(offsets[rows[keep]], years[rows[keep]],
                                       weight[rows[keep]], motion_allowed(rows[keep]))

            def snr_d2(result, keep, rows=rows):
                return _snr_distances(offsets[rows], years[rows], weight[rows],
                                      *result[:2], keep)

            result, keep = _clipped_astrometry(snr, snr_d2, rows.size, astrometry_clip, 3)
            used = rows[keep]
        if result is not None:
            use_motion = motion_allowed(used)
            meastab['astrom_used'][used] = True
            objtab['astrom_nclip'][i] = len(rows) - len(used)
        if result is None:
            # Nothing usable: keep the previous position and motion, report
            # no uncertainties and leave the source out of this update.
            objtab['astrom_flag'][i] = ASTROM_NOT_UPDATED
            objtab['astrom_nclip'][i] = 0
            objtab['pm_fitted'][i] = False
            for name in (*_ASTROMETRY_ERRORS, 'astrom_rchisq'):
                objtab[name][i] = np.nan
            objtab['astrom_ndof'][i] = 0
            continue
        position, motion, fit_cov, ndof, rchisq = result
        objtab['astrom_flag'][i] = flag

        errors = np.sqrt(np.diag(fit_cov))
        objtab['cenraerr'][i], objtab['cendecerr'][i] = errors[:2]
        if use_motion:
            objtab['cenpmraerr'][i], objtab['cenpmdecerr'][i] = errors[2:4]
        else:
            objtab['cenpmraerr'][i] = objtab['cenpmdecerr'][i] = np.nan
        objtab['astrom_rchisq'][i] = rchisq
        objtab['astrom_ndof'][i] = max(ndof, 0)

        positions[i] = position
        updated[i] = True
        objtab['cenpmra'][i], objtab['cenpmdec'][i] = motion
        objtab['pm_fitted'][i] = use_motion
    centers = origins[updated].spherical_offsets_by(positions[updated, 0] * u.mas,
                                                    positions[updated, 1] * u.mas)
    objtab['cenra'][updated] = centers.ra.deg
    objtab['cendec'][updated] = centers.dec.deg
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

def compute_image_coordinates(objtab,wcs,imtime,refepoch, *, projection=None, shift=None):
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
    shift : array (n, 2), optional
       Apparent offset (east, north; mas) added after the motion, e.g. the
       differential chromatic refraction of each source in this exposure.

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
    east = np.asarray(objtab['cenpmra']) * years
    north = np.asarray(objtab['cenpmdec']) * years
    if shift is not None:
        shift = np.asarray(shift, dtype=float)
        east, north = east + shift[:, 0], north + shift[:, 1]
    position = center.spherical_offsets_by(east * u.mas, north * u.mas)
    ra, dec = position.ra.deg, position.dec.deg
    if projection is None:
        x, y = wcs.world_to_pixel(position)
    else:
        x, y = projection.to_pixels(ra, dec).T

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
        # Inverse-variance mean in flux: f = 10**(-0.4 m), sigma_f = f*sigma_m/1.0857.
        flux = 10.0**(-0.4*meas1['mag'])
        fluxwt = 1.0/(flux*meas1['magerr']/_MAG_PER_LN)**2
        np.add.at(totalwt[:,ufiltind], meas1['objid']-1, fluxwt)
        np.add.at(totalfluxwt[:,ufiltind], meas1['objid']-1, flux*fluxwt)
        np.add.at(ndet[:,ufiltind], meas1['objid']-1, 1)

    # Now average the photometry in each unique filter
    for i,f in enumerate(ufilters):
        ind, = np.where(ndet[:,i] > 0)
        objtab['ndet'+f] = ndet[:,i]
        if len(ind)>0:
            newflux = totalfluxwt[ind,i]/totalwt[ind,i]
            newmag = -2.5*np.log10(newflux)
            newerr = _MAG_PER_LN*np.sqrt(1.0/totalwt[ind,i])/newflux
            objtab[f+'mag'][ind] = newmag
            objtab[f+'magerr'][ind] = newerr

    return objtab

@contextmanager
def _scratch_image(statefile, weightfile):
    """Map one spilled exposure and release both files before cleanup."""
    with ExitStack() as mappings:
        mapped = np.load(statefile, mmap_mode='r+')
        mappings.callback(mapped._mmap.close)
        weights = np.load(weightfile, mmap_mode='r')
        mappings.callback(weights._mmap.close)
        # Sky was removed once. A broadcast zero avoids another full image.
        # Shared updates survive reopening without a synchronous disk write.
        yield _weighted_residual(mapped, weights)


def _weighted_residual(data, weights):
    residual = CCDData(data, sky=np.broadcast_to(0., data.shape))
    residual._forced_weights = weights
    return residual


class _ExposureStore:
    """Keep residual and inverse-variance planes in RAM until the cache is full."""

    def __init__(self, stack, budget_bytes, scratch_dir):
        self.stack = stack
        self.budget_bytes = budget_bytes
        self.scratch_dir = scratch_dir
        self.directory = None
        self.ram = {}
        self.spilled = {}
        self.ram_bytes = 0
        self.disk_bytes = 0

    @contextmanager
    def open(self, index, info):
        if index not in self.ram and index not in self.spilled:
            image = CCDData.read(info['file'])
            error = image.error
            image.data[:] -= image.sky
            invalid = ~np.isfinite(image.data)
            if image.mask is not None:
                # Bad-pixel masks (saturation, cosmetics, cosmic rays) carry
                # no information; they must not enter the forced fits.
                invalid |= np.asarray(image.mask) != 0
            image.data[invalid] = 0
            weights = np.array(error, dtype=np.float64, order='C', copy=True)
            invalid |= ~np.isfinite(weights) | (weights <= 0)
            # Inverse variance in the image's own units; zero for unusable pixels.
            np.square(weights, out=weights)
            np.reciprocal(weights, out=weights, where=~invalid)
            weights[invalid] = 0.0
            total_bytes = image.data.nbytes + weights.nbytes
            if self.ram_bytes + total_bytes <= self.budget_bytes:
                # Detach the two planes from the original FITS metadata and sky.
                self.ram[index] = _weighted_residual(image.data, weights)
                self.ram_bytes += total_bytes
            else:
                if self.directory is None:
                    self.directory = Path(self.stack.enter_context(
                        TemporaryDirectory(prefix='prometheus-forced-', dir=self.scratch_dir)
                    ))
                statefile = self.directory / f'{index}.npy'
                weightfile = self.directory / f'{index}.weight.npy'
                np.save(statefile, image.data)
                np.save(weightfile, weights)
                self.spilled[index] = (statefile, weightfile)
                self.disk_bytes += total_bytes
            del image, error, weights, invalid

        if index in self.ram:
            yield self.ram[index]
        else:
            with _scratch_image(*self.spilled[index]) as image:
                yield image


def _fit_exposure(info, store, index, objects, measurements, refepoch, recenter,
                  projection_mode, projection_tolerance, weighting, selected=None,
                  raw_steps=False, reference=None, fitradius_fwhm=0.5, satwing=3.0):
    """Update one residual image and record independent centroid corrections.

    Parameters
    ----------
    info : dict
        Per-exposure information (PSF, WCS, epoch, projection, ...).
    store : _ExposureStore
        Holds the residual images.
    index : int
        Index of this exposure.
    objects : astropy.table.Table
        Sources measured in this exposure, at their current tracks.
    measurements : astropy.table.Table
        This exposure's measurement rows, updated in place. If it has
        shift columns (``dcr_east``/``dcr_north``, ``mag_east``/``mag_north``),
        each model is placed at the shifted (apparent) position.
    refepoch : astropy.time.Time
        Reference epoch of the tracks.
    recenter : bool
        Fit centroid corrections as well as fluxes.
    projection_mode, projection_tolerance
        How sky positions are projected to pixels (see `forced`).
    weighting : str
        Astrometric weighting scheme (see `forced`).
    selected : numpy.ndarray of bool, optional
        Which of this exposure's measurement rows are being fitted; None
        for all of them.
    raw_steps : bool, optional
        If True, the native kernel reports full Gauss-Newton centroid steps
        with no per-exposure line search or step limit (source-level step
        control). The Python fallback, used only when the native kernel is
        unavailable, still limits its steps.
    reference : astropy.table.Table, optional
        With ``raw_steps`` only: the same sources at their last accepted
        tracks. The kernel then reports each visit's chi-square at the trial
        and at the reference position for the step acceptance test.
    fitradius_fwhm : float, optional
        Fitting radius in units of the PSF FWHM (default 0.5).
    satwing : float, optional
        For saturated stars (``objects['satstar']`` True, with a masked hole
        in this exposure's ``info['satholes']``): fit radius beyond the hole,
        in units of the PSF FWHM (default 3).
    """
    if not len(measurements):
        return
    psf, wcs = info['psf'], info['wcs']
    with store.open(index, info) as residual:
        epoch = Time(info['jd'], format='jd')
        projection = info.get('projection') if recenter else None
        if projection is not None:
            # Affine projections are anchored per source; use the rows fitted.
            projection = projection.select(selected)
        shift = _apparent_shift(measurements)
        ra, dec, x, y = compute_image_coordinates(
            objects, wcs, epoch, refepoch, projection=projection, shift=shift)
        if projection_mode != 'exact' and 'projection' not in info and selected is None:
            info['projection'] = build_projection(
                projection_mode, wcs, residual.shape, np.column_stack((x, y)),
                projection_tolerance)
        old_positions = np.column_stack((measurements['x'], measurements['y']))
        proposed = measurements.copy()
        proposed['x'][:], proposed['y'][:] = x, y
        # Cache the fitting radius per exposure. Empirical FWHM requires evaluating
        # the PSF stamp and tracing its half-maximum contour.
        if 'fitradius' not in info:
            info['fitradius'] = fitradius_fwhm * psf.fwhm()
        fitradius = info['fitradius']
        if info.get('satholes') is not None and 'satstar' in objects.colnames:
            # Saturated stars have no usable core pixels; fit their wings.
            fitradius = saturated.forced_radii(
                info['satholes'], x, y, np.asarray(objects['satstar'], dtype=bool),
                fitradius, info.setdefault('fwhm', psf.fwhm()), satwing=satwing)
        references = None
        if raw_steps and recenter and reference is not None:
            *_, ref_x, ref_y = compute_image_coordinates(
                reference, wcs, epoch, refepoch, projection=projection, shift=shift)
            references = np.column_stack((ref_x, ref_y))
        native = _solve_native(psf, residual, proposed, fitradius, recenter, old_positions,
                               raw_steps=raw_steps, references=references)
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
            for name in _PIXEL_COVARIANCE:
                result[name][~inside] = np.nan
            for name in ('amp', 'amp_error', 'dx', 'dy', 'chisq', 'npix'):
                result[name][~inside] = 0
            if np.any(inside):
                active, residual = solve(psf, residual, proposed[inside],
                                         fitradius=(fitradius if np.isscalar(fitradius)
                                                    else fitradius[inside]),
                                         recenter=recenter)
                result[inside] = active
        measurements['ra'][:], measurements['dec'][:] = ra, dec
        measurements['x'][:], measurements['y'][:] = x, y
        measurements['damp'][:] = result['amp'] - measurements['amp']
        for name in ('amp', 'amp_error', 'dx', 'dy', 'chisq', 'npix'):
            measurements[name][:] = result[name]
        if references is not None:
            for name in _STEP_CHISQ:
                measurements[name][:] = result[name]
        if recenter:
            for name in _PIXEL_COVARIANCE:
                measurements[name][:] = result[name]
            for error, variance in (('dxerr', 'cov_xx'), ('dyerr', 'cov_yy')):
                measurements[error][:] = np.sqrt(np.where(result[variance] > 0,
                                                          result[variance], np.nan))
            cx, cy = x + result['dx'], y + result['dy']
            if projection is None:
                revised = wcs.pixel_to_world(cx, cy)
                corrected_ra, corrected_dec = revised.ra.deg, revised.dec.deg
            else:
                corrected_ra, corrected_dec = projection.to_world(np.column_stack((cx, cy))).T
            measurements['dra'][:] = (corrected_ra - ra + 180.0) % 360.0 - 180.0
            measurements['ddec'][:] = corrected_dec - dec
            # The final flux pass resets dra/ddec; keep this visit's measured
            # centroid on the sky for post-fit astrometric diagnostics.
            measurements['visit_ra'][:] = corrected_ra % 360.0
            measurements['visit_dec'][:] = corrected_dec
            if weighting == 'centroid':
                covariance = _covariance_matrix(np.column_stack(
                    [result[name] for name in _PIXEL_COVARIANCE]))
                sky_cov = _sky_centroid_covariance(wcs, projection, cx, cy, corrected_dec, covariance)
                for name, a, b in zip(_SKY_COVARIANCE, (0, 0, 1), (0, 1, 1)):
                    measurements[name][:] = sky_cov[:, a, b]
        else:
            measurements['dra'][:] = 0
            measurements['ddec'][:] = 0


def _paired_totals(meastab, nobj):
    """Per-source totals of the trial and reference step chi-squares.

    Only visits with both values count, so the two sums cover the same
    visits; the third return value is that number of visits.
    """
    trial = np.asarray(meastab[_STEP_CHISQ[0]], dtype=float)
    ref = np.asarray(meastab[_STEP_CHISQ[1]], dtype=float)
    good = (np.asarray(meastab['npix']) > 0) & np.isfinite(trial) & np.isfinite(ref)
    owners = np.asarray(meastab['objindex'])[good]
    return (np.bincount(owners, weights=trial[good], minlength=nobj),
            np.bincount(owners, weights=ref[good], minlength=nobj),
            np.bincount(owners, minlength=nobj))


def _mean_chisq(meastab, nobj):
    """Per-source mean of the per-visit reduced chi-square (NaN if none)."""
    npix = np.asarray(meastab['npix'], dtype=float)
    chisq = np.asarray(meastab['chisq'], dtype=float)
    good = (npix > 0) & np.isfinite(chisq)
    owners = np.asarray(meastab['objindex'])[good]
    total = np.bincount(owners, weights=chisq[good], minlength=nobj)
    count = np.bincount(owners, minlength=nobj)
    out = np.full(nobj, np.nan)
    np.divide(total, count, out=out, where=count > 0)
    return out


def _combined_snr(meastab, nobj):
    """sqrt(sum over visits of (amp/amp_error)^2) per source."""
    amp = np.asarray(meastab['amp'], dtype=float)
    err = np.asarray(meastab['amp_error'], dtype=float)
    good = (np.asarray(meastab['npix']) > 0) & np.isfinite(amp) & np.isfinite(err) & (err > 0)
    owners = np.asarray(meastab['objindex'])[good]
    return np.sqrt(np.bincount(owners, weights=(amp[good] / err[good])**2, minlength=nobj))


class _SourceSteps:
    """Source-level step limiting and acceptance for forced astrometry.

    Each sweep measures, in every exposure, a source's chi-square with it at
    its current (trial) track and at its last accepted (reference) track,
    over the same pixel box in the same residual image (see reference()).
    review() sums both over the visits: if the trial total is higher (by
    more than 1e-3 plus a 1e-8 fraction, so rounding does not count), the
    last move is halved (undone after three halvings) and the step limit
    halved. Comparing within one sweep keeps neighbours' moves and the
    moving fit box out of the test; a faint source's real improvement is
    smaller than either. limit() caps the move proposed by the combined
    fit. Moves are held as east/north mas offsets and mas/yr motion changes
    from the accepted track.
    """
    _MAX_HALVINGS = 3

    def __init__(self, objects, limit_mas, span):
        n = len(objects)
        self.base_limit = float(limit_mas)
        self.span = span
        self.limit_mas = np.full(n, self.base_limit)
        self.have_ref = np.zeros(n, dtype=bool)
        self.ref_track = np.zeros((n, 4))   # ra, dec (deg), pmra, pmdec
        self.step = np.zeros((n, 4))        # east, north (mas), dpmra, dpmdec
        self.halvings = np.zeros(n, dtype=int)

    @staticmethod
    def _track(objects, rows):
        return np.column_stack([np.asarray(objects[name][rows], dtype=float)
                                for name in ('cenra', 'cendec', 'cenpmra', 'cenpmdec')])

    def _place(self, objects, rows):
        ref = self.ref_track[rows]
        origin = SkyCoord(ref[:, 0], ref[:, 1], unit='deg')
        moved = origin.spherical_offsets_by(self.step[rows, 0] * u.mas,
                                            self.step[rows, 1] * u.mas)
        objects['cenra'][rows] = moved.ra.deg
        objects['cendec'][rows] = moved.dec.deg
        objects['cenpmra'][rows] = ref[:, 2] + self.step[rows, 2]
        objects['cenpmdec'][rows] = ref[:, 3] + self.step[rows, 3]

    def reference(self, objects):
        """objects with each source's track set to its last accepted one."""
        track = np.where(self.have_ref[:, None], self.ref_track,
                         self._track(objects, slice(None)))
        return Table(track, names=('cenra', 'cendec', 'cenpmra', 'cenpmdec'))

    def review(self, objects, meastab, fit_now):
        """Accept or reject the last move of each source in fit_now."""
        trial, ref, count = _paired_totals(meastab, len(objects))
        worse = (fit_now & self.have_ref & (count > 0)
                 & (trial > ref * (1 + 1e-8) + 1e-3))
        rejected = worse & np.any(self.step != 0, axis=1)
        rows = np.flatnonzero(rejected)
        if rows.size:
            self.halvings[rows] += 1
            undo = rows[self.halvings[rows] > self._MAX_HALVINGS]
            self.step[rows] *= 0.5
            self.step[undo] = 0.0
            self.limit_mas[rows] *= 0.5
            self._place(objects, rows)
        accept = np.flatnonzero(fit_now & ~rejected)
        self.have_ref[accept] = True
        self.ref_track[accept] = self._track(objects, accept)
        self.halvings[accept] = 0
        grow = accept[self.have_ref[accept]]
        self.limit_mas[grow] = np.minimum(2 * self.limit_mas[grow], self.base_limit)
        return rejected

    def limit(self, base, objects, fit_now):
        """Cap the moves the combined fit proposed; return which were capped."""
        rows = np.flatnonzero(fit_now)
        limited = np.zeros(len(objects), dtype=bool)
        if not rows.size:
            return limited
        old = SkyCoord(base['cenra'][rows], base['cendec'][rows], unit='deg')
        new = SkyCoord(objects['cenra'][rows], objects['cendec'][rows], unit='deg')
        east, north = old.spherical_offsets_to(new)
        dpm = np.column_stack((objects['cenpmra'][rows] - base['cenpmra'][rows],
                               objects['cenpmdec'][rows] - base['cenpmdec'][rows]))
        size = np.hypot(east.mas, north.mas) + self.span * np.hypot(dpm[:, 0], dpm[:, 1])
        factor = np.ones(rows.size)
        over = size > self.limit_mas[rows]
        factor[over] = self.limit_mas[rows][over] / size[over]
        limited[rows[over]] = True
        self.step[rows] = np.column_stack((east.mas * factor, north.mas * factor,
                                           dpm * factor[:, None]))
        self._place(objects, rows)
        return limited


def _position_sigma(objtab, span):
    """Combined position and span-scaled motion uncertainty in mas; 0 if unknown."""
    position = np.hypot(np.asarray(objtab['cenraerr'], dtype=float),
                        np.asarray(objtab['cendecerr'], dtype=float))
    motion = np.hypot(np.asarray(objtab['cenpmraerr'], dtype=float),
                      np.asarray(objtab['cenpmdecerr'], dtype=float))
    motion = np.where(np.isfinite(motion), motion, 0.0)
    sigma = np.hypot(position, span * motion)
    return np.where(np.isfinite(sigma), sigma, 0.0)


# Measurement columns (east, north; mas) holding known apparent shifts of each
# visit's centroid from the source's true track. Their sum is applied.
_SHIFT_COLUMNS = (('dcr_east', 'dcr_north'), ('mag_east', 'mag_north'))


def _apparent_shift(meastab):
    """Total known apparent shift of each visit's centroid.

    Parameters
    ----------
    meastab : astropy.table.Table
        Measurement table. Any of the column pairs in ``_SHIFT_COLUMNS``
        (DCR, magnitude term) that are present are added.

    Returns
    -------
    numpy.ndarray, shape (n, 2), or None
        Shift (east, north) in mas, the apparent position minus the true
        one; None when the table has none of the shift columns.
    """
    total = None
    for east, north in _SHIFT_COLUMNS:
        if east in meastab.colnames:
            part = np.column_stack((np.asarray(meastab[east], dtype=float),
                                    np.asarray(meastab[north], dtype=float)))
            total = part if total is None else total + part
    return total


def magnitude_shifts(terms, objindex, imindex, nexp):
    """Per-visit apparent shift from a magnitude-dependent astrometric term.

    Parameters
    ----------
    terms : dict
        The ``magterm`` option of `forced`, with keys:

        ``'mag'`` : array_like of float
            Magnitude of each master source, in the master catalog order.
            NaN where unknown: such sources get only the offset.
        ``'m0'`` : float
            Reference magnitude, at which the slope term is zero.
        ``'slopes'`` : array_like, shape (nexp, 2)
            Per-exposure slope (east, north) in mas per magnitude: a source
            one magnitude fainter than ``m0`` appears this far east and
            north of its true position. NaN means no term.
        ``'offsets'`` : array_like, shape (nexp, 2), optional
            Per-exposure constant shift (east, north) in mas.
    objindex : array_like of int, shape (n,)
        Index of each visit's source in the master catalog.
    imindex : array_like of int, shape (n,)
        Index of each visit's exposure.
    nexp : int
        Number of exposures.

    Returns
    -------
    numpy.ndarray, shape (n, 2)
        Shift (east, north) in mas: the apparent position minus the true
        one.

    Raises
    ------
    ValueError
        If ``m0`` is missing or ``slopes``/``offsets`` do not have shape
        (nexp, 2).

    Notes
    -----
    The shift of visit i is ``offsets[j] + slopes[j] * (mag[s] - m0)`` for
    source s in exposure j. Calibrate the coefficients on reference stars
    (for example Gaia stars that are not held out) from an uncorrected run.
    """
    if 'm0' not in terms:
        raise ValueError('magterm needs a reference magnitude m0')
    objindex = np.asarray(objindex, dtype=int)
    imindex = np.asarray(imindex, dtype=int)
    mag = np.asarray(terms['mag'], dtype=float)
    slopes = np.asarray(terms['slopes'], dtype=float)
    if slopes.shape != (nexp, 2):
        raise ValueError('magterm slopes must have shape (number of exposures, 2)')
    offsets = np.asarray(terms.get('offsets', np.zeros((nexp, 2))), dtype=float)
    if offsets.shape != (nexp, 2):
        raise ValueError('magterm offsets must have shape (number of exposures, 2)')
    # Unknown magnitudes and missing coefficients contribute nothing.
    dm = np.nan_to_num(mag[objindex] - float(terms['m0']))
    return np.nan_to_num(offsets)[imindex] + np.nan_to_num(slopes)[imindex] * dm[:, None]


def _setup_magterm(terms, objects, measurements, nexp):
    """Compute and store each visit's magnitude-term shift before the fit.

    Parameters
    ----------
    terms : dict
        The ``magterm`` option of `forced`; see `magnitude_shifts`.
    objects : astropy.table.Table
        Master source table. It gets a ``magterm_mag`` column and
        ``magterm_m0`` metadata.
    measurements : astropy.table.Table
        Visit table with ``objindex`` and ``imindex``. It gets the columns
        ``mag_east`` and ``mag_north`` (mas).
    nexp : int
        Number of exposures.

    Raises
    ------
    ValueError
        If ``terms['mag']`` does not have one value per source, or the
        coefficients have the wrong shape.
    """
    mag = np.asarray(terms['mag'], dtype=float)
    if mag.shape != (len(objects),):
        raise ValueError('magterm mag must have one value per master source')
    shift = magnitude_shifts(terms, measurements['objindex'], measurements['imindex'], nexp)
    measurements['mag_east'] = shift[:, 0]
    measurements['mag_north'] = shift[:, 1]
    objects['magterm_mag'] = mag
    objects.meta['magterm_m0'] = float(terms['m0'])


def _setup_dcr(correction, objects, measurements, iminfo):
    """Compute and store each visit's DCR shift before the fit starts.

    Parameters
    ----------
    correction : dict
        The ``dcr`` option of `forced`; see `prometheus.dcr.visit_shifts`
        for its keys. ``'ccds'`` (one label per exposure) may be given;
        otherwise it is taken from the DETPOS or CCDNUM header keyword
        when ``'ccd_terms'`` is set.
    objects : astropy.table.Table
        Master source table, with ``cenra0`` and ``cendec0`` columns. It
        gets a ``dcr_color`` column and ``dcr_*`` metadata recording what
        was applied (FITS-safe: dicts are stored as their repr).
    measurements : astropy.table.Table
        Visit table with ``objindex``, ``imindex`` and ``jd``. It gets the
        columns ``dcr_east`` and ``dcr_north`` (mas).
    iminfo : list of dict
        Per-exposure information, with ``'filter'`` and ``'header'``.

    Raises
    ------
    ValueError
        If ``correction['color']`` does not have one value per source.
    """
    from . import dcr as _dcr
    color = np.asarray(correction['color'], dtype=float)
    if color.shape != (len(objects),):
        raise ValueError('dcr color must have one value per master source')
    bands = [info['filter'] for info in iminfo]
    ccds = correction.get('ccds')
    if ccds is None and correction.get('ccd_terms'):
        ccds = [str(info['header'].get('DETPOS', info['header'].get('CCDNUM', ''))).strip()
                for info in iminfo]
    owner = np.asarray(measurements['objindex'])
    shift = _dcr.visit_shifts(correction, owner, measurements['imindex'], measurements['jd'],
                              np.asarray(objects['cenra0'])[owner],
                              np.asarray(objects['cendec0'])[owner], bands, ccds)
    measurements['dcr_east'] = shift[:, 0]
    measurements['dcr_north'] = shift[:, 1]
    objects['dcr_color'] = color
    # Flat, FITS-safe record of what was applied.
    for key in ('k1', 'k2', 'c0'):
        if key in correction:
            value = correction[key]
            objects.meta[f'dcr_{key}'] = (repr({str(k): float(v) for k, v in value.items()})
                                          if isinstance(value, dict) else float(value))
    objects.meta['dcr_translations'] = correction.get('translations') is not None
    objects.meta['dcr_ccd_terms'] = bool(correction.get('ccd_terms'))


def forced(files, mastertab=None, fitpm=True, refepoch=None, maxiter=50,
           verbose=True, *, minfitpm=3, mindeltat=365.25,
           position_tolerance=0.001, flux_tolerance=0.001, scratch_dir=None,
           ram_budget_mib=256, projection_mode='exact', projection_tolerance_mas=0.1,
           astrometry_weighting='centroid', master_method='catalog', master_options=None,
           freeze_converged=True, astrometric_floor_mas=0.0, astrometry_clip=None,
           relative_tolerance=None, step_control='visit', step_limit_mas=None,
           position_prior_mas=None, min_astrometric_snr=None, dcr=None,
           fitradius_fwhm=0.5, magterm=None, satstars=False, satkill=2.0, satwing=3.0,
           satringsnr=20.0):
    """Fit shared sky positions and independent fluxes across FITS exposures.

    With fitpm=True, fit linear tangential proper motion for sources measured
    at minfitpm or more distinct epochs spanning mindeltat days. The default
    reference epoch is the mean observation date. Position convergence is
    measured in arcseconds across the observing span. Flux convergence is
    measured relative to amplitude or its uncertainty, whichever is larger.

    relative_tolerance, if set, also accepts changes below that fraction of
    the source's own uncertainty: a position change (plus span times the
    motion change) below relative_tolerance times the combined position and
    span-scaled motion error, and a flux change below relative_tolerance
    times amp_error. The absolute tolerances still apply, so bright sources
    are judged as before; faint or crowded sources whose fits jitter well
    inside their errors are allowed to converge. Sources without finite
    astrometric errors use the absolute tolerance alone.

    Cache up to ram_budget_mib MiB of residual and inverse-variance planes in RAM.
    Exposures that do not fit spill to temporary files under scratch_dir
    (the system temporary directory by default). Use zero to always spill.
    The budget excludes catalogs and the working arrays for the active exposure.

    By default, sources leave the iterative fits after two consecutive
    sweeps within both convergence tolerances. Their models remain in the
    residual images. A final flux pass visits all sources at their fitted
    positions. Set freeze_converged=False to keep all sources active.

    Use master_method='joint' to add native-pixel joint detections when no
    master catalog is supplied. Pass detection settings in master_options.

    The astrometric fit uses per-visit centroid covariance by default.
    Set astrometry_weighting='snr' to use flux S/N weighting.

    astrometric_floor_mas adds a per-visit error in quadrature to the east
    and north centroid errors, for per-exposure WCS errors (centroid
    weighting only; S/N weights are relative). astrometry_clip, if set,
    rejects visits more than that many sigma (2-D) from the fitted track,
    iterating up to five times; the measurement column 'astrom_used' and
    the source column 'astrom_nclip' record the result.

    step_control chooses where centroid steps are limited and accepted.
    'visit' (the default) line-searches and limits each exposure's step to
    0.5 px before the exposures are combined. 'source' takes each
    exposure's full Gauss-Newton step, combines them, limits the combined
    move (position change plus span times the motion change) to
    step_limit_mas (default half the median pixel scale), and accepts it
    only if the source's total chi-square over all exposures does not rise.
    The next sweep measures each exposure's chi-square at the new and at
    the last accepted track over the same pixels in the same residual
    image, so neither the moving fit box nor neighbours' changes between
    sweeps enter the comparison. A rejected move is halved (at most three
    times, then undone) and that source's step limit halved; an accepted
    move doubles the limit back toward step_limit_mas.

    position_prior_mas, if set, adds a Gaussian prior of that width (mas,
    per axis) pulling each source's reference-epoch position toward its
    master position (centroid weighting only).

    min_astrometric_snr, if set, holds sources whose combined flux S/N over
    all exposures (sqrt of the summed (amp/amp_error)^2, from the first
    sweep at the master positions) is below it: they keep the master
    position with no proper motion, get astrom_flag 3 and NaN astrometric
    errors, and only their fluxes are fitted. 'astrom_snr' records the S/N
    for every source.

    fitradius_fwhm sets each exposure's fitting radius in units of its PSF
    FWHM (default 0.5; the single-image fit uses 1.0).

    dcr, if given, corrects differential chromatic refraction (and any
    per-exposure translation) during the fit: a dict with 'k1', 'color'
    (one per master source, NaN for none), 'c0' and optionally 'k2',
    'ccd_terms', 'ccds' (one label per exposure; default the DETPOS or
    CCDNUM header keyword), 'translations', 'site' and 'hour_angle'; see
    prometheus.dcr.visit_shifts. Each source's model is placed at its
    refracted position in every exposure and the shift is removed before
    the track fit, so positions and motions are refraction-free. The
    shift applied is in the measurement columns 'dcr_east' and
    'dcr_north' (mas); 'visit_ra'/'visit_dec' stay the measured
    (refracted) centroids, which is what dcr.fit_dcr expects. Fit the
    coefficients first with dcr.fit_dcr on an uncorrected run.

    magterm, if given, corrects a magnitude-dependent astrometric term in
    the same way: a dict with 'mag' (one per master source, NaN for none),
    'm0', 'slopes' (per exposure, east and north, mas per magnitude) and
    optionally 'offsets' (per exposure, mas); see magnitude_shifts. The
    shift applied is in the measurement columns 'mag_east' and
    'mag_north' (mas). It adds to any DCR shift.

    objects.meta['sweep_log'] lists, for each sweep, how many active
    sources failed the position test, the flux test, or both, and (with
    step_control='source') how many moves were limited or rejected. The
    source column 'conv_fail' holds the last sweep's failures as bits:
    1 position, 2 flux, 4 non-finite chi-square.

    Set projection_mode to 'affine' or 'polynomial' to test native WCS
    approximations during sweeps. The output uses the full WCS.

    satstars=True handles stars whose cores are masked (saturated in the
    first read): each exposure's mask is searched for holes with a bright
    ring (satringsnr is the minimum ring S/N), the holes are merged across
    exposures, the master list gets one source per saturated star (ring
    fragments within the hole plus half a FWHM are removed, and joint-only
    detections out to satkill FWHM beyond the hole), and in each exposure
    where such a star is saturated it is fit to its unmasked wings with a
    radius satwing FWHM beyond the hole. The master list gains ``satstar``
    and ``satrhole_arcsec`` columns.

    Returns the source catalog and the per-exposure measurement table.
    """
    if maxiter < 1 or minfitpm < 2 or not np.isfinite(mindeltat) or mindeltat < 0:
        raise ValueError('maxiter must be positive, minfitpm >= 2 and mindeltat >= 0')
    if not (0 < position_tolerance < np.inf and 0 < flux_tolerance < np.inf):
        raise ValueError('position_tolerance and flux_tolerance must be positive and finite')
    if not np.isfinite(ram_budget_mib) or ram_budget_mib < 0:
        raise ValueError('ram_budget_mib must be finite and non-negative')
    if astrometry_weighting not in ('centroid', 'snr'):
        raise ValueError('astrometry_weighting must be centroid or snr')
    if not (np.isfinite(astrometric_floor_mas) and astrometric_floor_mas >= 0):
        raise ValueError('astrometric_floor_mas must be finite and non-negative')
    if astrometry_clip is not None and not (np.isfinite(astrometry_clip) and astrometry_clip > 0):
        raise ValueError('astrometry_clip must be None or a positive number of sigma')
    if relative_tolerance is not None and not (np.isfinite(relative_tolerance)
                                               and relative_tolerance > 0):
        raise ValueError('relative_tolerance must be None or a positive fraction of sigma')
    if step_control not in ('visit', 'source'):
        raise ValueError("step_control must be 'visit' or 'source'")
    if step_limit_mas is not None and not (np.isfinite(step_limit_mas) and step_limit_mas > 0):
        raise ValueError('step_limit_mas must be None or positive and finite')
    if position_prior_mas is not None and not (np.isfinite(position_prior_mas)
                                               and position_prior_mas > 0):
        raise ValueError('position_prior_mas must be None or positive and finite')
    if min_astrometric_snr is not None and not (np.isfinite(min_astrometric_snr)
                                                and min_astrometric_snr >= 0):
        raise ValueError('min_astrometric_snr must be None or non-negative and finite')
    source_steps = step_control == 'source'
    if source_steps and forced_recenter_raw_f64 is None:
        raise ValueError("step_control='source' needs the native forced kernels")
    if projection_mode not in ('exact', 'affine', 'polynomial'):
        raise ValueError('projection_mode must be exact, affine or polynomial')
    if not 0 < projection_tolerance_mas < np.inf:
        raise ValueError('projection_tolerance_mas must be positive and finite')
    iminfo = getimageinfo([os.fspath(file) for file in files], verbose=verbose)
    if not iminfo:
        raise ValueError('No images with companion Prometheus files to process')
    if master_method not in ('catalog', 'joint'):
        raise ValueError('master_method must be catalog or joint')
    if mastertab is None:
        options = dict(master_options or {})
        if master_method == 'joint':
            from ._joint_detection import build_master

            options.setdefault('scratch_dir', scratch_dir)
            mastertab = build_master(iminfo, makemastertab, **options)
        else:
            mastertab = makemastertab(iminfo, **options)
    elif isinstance(mastertab, (str, os.PathLike)):
        mastertab = Table.read(mastertab)
    if satstars:
        # Saturated stars: find masked holes in every exposure, then replace
        # the ring fragments in the master list with one source per star.
        holelists = []
        for info in iminfo:
            info['satholes'] = saturated.exposure_holes(info, ring_snr=satringsnr)
            holelists.append(info['satholes'])
            if verbose:
                print('{:s}: {:d} saturated stars'.format(info['file'], len(info['satholes'])))
        satlist = saturated.merge_holes(holelists)
        mastertab, nremoved = saturated.clean_master(mastertab, satlist, kill=satkill)
        if verbose:
            print('{:d} saturated stars; {:d} ring fragments removed from the master list'
                  .format(len(satlist), nremoved))
    if len(mastertab) == 0:
        raise ValueError('No sources in the master catalog')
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
    if dcr is not None:
        _setup_dcr(dcr, objects, measurements, iminfo)
    if magterm is not None:
        _setup_magterm(magterm, objects, measurements, len(iminfo))

    settled = False
    nobj = len(objects)
    frozen = np.zeros(nobj, dtype=bool)
    stable_last_sweep = np.zeros(nobj, dtype=bool)
    held = np.zeros(nobj, dtype=bool)
    objects['astrom_snr'] = np.nan
    objects['conv_fail'] = 0
    sweep_log = []
    if source_steps:
        if step_limit_mas is None:
            scales = [np.mean(proj_plane_pixel_scales(info['wcs'])) * 3.6e6 for info in iminfo]
            step_limit_mas = 0.5 * float(np.median(scales))
        step_state = _SourceSteps(objects, step_limit_mas, span)
        for name in _STEP_CHISQ:
            measurements[name] = np.full(len(measurements), np.nan)
    with ExitStack() as storage:
        store = _ExposureStore(storage, int(ram_budget_mib * 1024**2), scratch_dir)
        for iteration in range(maxiter + 2):
            final = iteration > maxiter or settled
            reference = (step_state.reference(objects)
                         if source_steps and iteration > 0 and not final else None)
            for i, info in enumerate(iminfo):
                start = info['startmeas']
                rows = measurements[start:start + info['nmeas']]
                selected = None
                if not final and np.any(frozen):
                    selected = ~frozen[rows['objindex']]
                    if not np.any(selected):
                        continue
                    if np.all(selected):
                        selected = None
                fitted = rows if selected is None else rows[selected]
                _fit_exposure(info, store, i,
                              objects[fitted['objindex']], fitted, refepoch,
                              recenter=iteration > 0 and not final,
                              projection_mode=projection_mode,
                              projection_tolerance=projection_tolerance_mas,
                              weighting=astrometry_weighting,
                              selected=selected, raw_steps=source_steps,
                              reference=None if reference is None
                              else reference[fitted['objindex']],
                              fitradius_fwhm=fitradius_fwhm, satwing=satwing)
                if selected is not None:
                    rows[selected] = fitted
            if final:
                break
            if iteration == 0:
                objects['astrom_snr'] = _combined_snr(measurements, nobj)
                if min_astrometric_snr is not None:
                    held = ~(objects['astrom_snr'] >= min_astrometric_snr)
                    objects['astrom_flag'][held] = ASTROM_LOW_SNR
                    objects['pm_fitted'][held] = False
                    for name in (*_ASTROMETRY_ERRORS, 'astrom_rchisq'):
                        objects[name][held] = np.nan
                continue

            active = ~frozen
            previous = objects[active]
            fit_now = active & ~held
            rejected = limited = np.zeros(nobj, dtype=bool)
            if source_steps:
                rejected = step_state.review(objects, measurements, fit_now)
                fit_now &= ~rejected
                proposal_base = objects.copy()
            update_object(objects, measurements, indices, refepoch, fitpm=fitpm,
                          minfitpm=minfitpm, mindeltat=mindeltat, weighting=astrometry_weighting,
                          astrometric_floor_mas=astrometric_floor_mas,
                          astrometry_clip=astrometry_clip,
                          position_prior_mas=position_prior_mas,
                          active=fit_now)
            if source_steps:
                limited = step_state.limit(proposal_base, objects, fit_now)
            other = active & ~fit_now
            if np.any(other):
                objects['chisq'][other] = _mean_chisq(measurements, nobj)[other]
            current = objects[active]
            old = SkyCoord(previous['cenra'], previous['cendec'], unit='deg')
            new = SkyCoord(current['cenra'], current['cendec'], unit='deg')
            motion_change = np.hypot(current['cenpmra'] - previous['cenpmra'],
                                     current['cenpmdec'] - previous['cenpmdec'])
            stable = old.separation(new).arcsec + span * motion_change / 1000
            limit = np.full(len(current), position_tolerance)
            scale = np.maximum(np.maximum(measurements['amp'], measurements['amp_error']), 1)
            flux_limit = flux_tolerance * scale
            if relative_tolerance is not None:
                limit = np.maximum(limit, _position_sigma(current, span) * relative_tolerance / 1000)
                amp_error = np.asarray(measurements['amp_error'], dtype=float)
                amp_error = np.where(np.isfinite(amp_error), amp_error, 0.0)
                flux_limit = np.maximum(flux_limit, relative_tolerance * amp_error)
            bad = np.abs(measurements['damp']) > flux_limit
            flux_unstable = np.zeros(len(objects), dtype=bool)
            flux_unstable[measurements['objindex'][bad]] = True
            position_fail = ~(stable < limit)
            flux_fail = flux_unstable[active]
            chisq_fail = ~np.isfinite(current['chisq'])
            converged = ~position_fail & ~flux_fail & ~chisq_fail
            objects['conv_fail'][active] = (position_fail * 1 + flux_fail * 2
                                            + chisq_fail * 4)
            sweep_log.append(dict(
                sweep=iteration, active=int(np.count_nonzero(active)),
                converged=int(np.count_nonzero(converged)),
                fail_position_only=int(np.count_nonzero(position_fail & ~flux_fail)),
                fail_flux_only=int(np.count_nonzero(flux_fail & ~position_fail)),
                fail_both=int(np.count_nonzero(position_fail & flux_fail)),
                fail_chisq=int(np.count_nonzero(chisq_fail)),
                steps_limited=int(np.count_nonzero(limited)),
                steps_rejected=int(np.count_nonzero(rejected)),
                held_low_snr=int(np.count_nonzero(held & active))))
            objects['converged'][active] = converged
            objects['niter'][active] = iteration
            if freeze_converged:
                frozen[active] = converged & stable_last_sweep[active]
                stable_last_sweep[active] = converged
                settled = np.all(frozen | ~np.isfinite(objects['chisq']))
            else:
                settled = np.all(objects['converged'] | ~np.isfinite(objects['chisq']))
            if verbose:
                entry = sweep_log[-1]
                print(f'Sweep {iteration}: {np.count_nonzero(objects["converged"])} '
                      f'of {len(objects)} sources converged; failing position '
                      f'{entry["fail_position_only"]}, flux {entry["fail_flux_only"]}, '
                      f'both {entry["fail_both"]}'
                      + (f'; steps limited {entry["steps_limited"]}, rejected '
                         f'{entry["steps_rejected"]}' if source_steps else ''))

    objects.meta['astrometry_weighting'] = astrometry_weighting
    objects.meta['astrometric_floor_mas'] = float(astrometric_floor_mas)
    objects.meta['astrometry_clip'] = astrometry_clip
    objects.meta['relative_tolerance'] = relative_tolerance
    objects.meta['step_control'] = step_control
    objects.meta['step_limit_mas'] = step_limit_mas
    objects.meta['position_prior_mas'] = position_prior_mas
    objects.meta['min_astrometric_snr'] = min_astrometric_snr
    objects.meta['sweep_log'] = sweep_log
    objects.meta['projection_mode'] = projection_mode
    objects.meta['fitradius_fwhm'] = float(fitradius_fwhm)
    objects.meta['projection_exposures'] = sum(info.get('projection') is not None for info in iminfo)
    objects.meta.update(residual_ram_bytes=store.ram_bytes,
                        residual_disk_bytes=store.disk_bytes,
                        residual_ram_exposures=len(store.ram),
                        residual_disk_exposures=len(store.spilled))
    del store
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
    for name in _STEP_CHISQ:
        if name in measurements.colnames:
            measurements.remove_column(name)
    return average_photometry(objects, measurements, indices, iminfo), measurements
