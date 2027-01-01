"""Forced photometry of a saturated star whose core is masked in every exposure."""
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
import astropy.units as u

from prometheus import forced, models, saturated

SIGMA = 1.5            # PSF Gaussian sigma (pixels)
SATFLUX = 3e6          # total flux of the saturated star
HOLE = 3.2             # radius of the masked core (pixels)


def make_exposures(tmp_path, nexp=4, fragments=True):
    """Write dithered exposures of a field with one saturated star.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    nexp : int, optional
        Number of exposures. Default is 4.
    fragments : bool, optional
        If True, each exposure's companion catalog has ring fragments around
        the saturated star instead of the star itself (as a normal
        single-image run would). Default is True.

    Returns
    -------
    files : list of pathlib.Path
        Image files (each has a ``_prometheus.fits`` companion).
    truth : astropy.table.Table
        True ``ra``, ``dec`` (deg) and ``flux`` of every star; row 0 is the
        saturated star and row 1 its neighbor.
    """
    rng = np.random.default_rng(7)
    center = SkyCoord(150.0, -30.0, unit='deg')
    n = 40
    east = np.concatenate([[0.0, 1.0], rng.uniform(-6, 6, n)])     # arcsec
    north = np.concatenate([[0.0, 0.25], rng.uniform(-6, 6, n)])
    flux = np.concatenate([[SATFLUX, 3e4], 10 ** rng.uniform(3.2, 4.6, n)])
    # Keep the random stars away from the saturated star.
    far = np.hypot(east, north) > 1.5
    far[:2] = True
    east, north, flux = east[far], north[far], flux[far]
    sky = center.spherical_offsets_by(east * u.arcsec, north * u.arcsec)
    truth = Table({'ra': sky.ra.deg, 'dec': sky.dec.deg, 'flux': flux})
    yy, xx = np.indices((130, 130))
    files = []
    for i in range(nexp):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        wcs.wcs.crval = [center.ra.deg, center.dec.deg]
        wcs.wcs.crpix = [65.3 + [0, 3.4, -2.7, 1.6][i % 4], 64.6 + [0, -2.2, 3.1, 2.5][i % 4]]
        wcs.wcs.cd = 0.11 / 3600 * np.array([[-1.0, 0.0], [0.0, 1.0]])
        header = wcs.to_header()
        header['DATE-OBS'] = (Time('2026-10-23') + i * 20 * u.min).isot
        header['EXPTIME'] = 60
        header['FILTER'] = 'F158'
        header['IMAGTYPE'] = 'Prometheus'
        psf = models.PSFGaussian([SIGMA, SIGMA, 0.0], npix=41)
        x, y = wcs.world_to_pixel(sky)
        amp = flux / psf.flux()
        signal = np.full(yy.shape, 100.0)
        psf.add(signal, Table({'amp': amp, 'x': x, 'y': y, 'sky': np.zeros(len(x))}), nocopy=True)
        image = signal + rng.normal(0, 1, signal.shape) * np.sqrt(signal + 25)
        error = np.sqrt(signal + 25)
        mask = np.hypot(xx - x[0], yy - y[0]) <= HOLE
        image[mask] = 0.0
        path = tmp_path / f'exp{i}.fits'
        fits.HDUList([fits.PrimaryHDU(image.astype(np.float32), header),
                      fits.ImageHDU(error.astype(np.float32)),
                      fits.ImageHDU(mask.astype(np.uint8))]).writeto(path)
        files.append(path)
        # Companion catalog: every star but the saturated one, plus (when
        # fragments=True) three ring fragments like a normal run finds.
        keep = np.arange(1, len(x))
        cra, cdec = list(sky.ra.deg[keep]), list(sky.dec.deg[keep])
        camp = list(amp[keep])
        if fragments:
            for ang in (0.3, 2.4, 4.4):
                fx, fy = x[0] + 4.2 * np.cos(ang), y[0] + 4.2 * np.sin(ang)
                r, d = wcs.pixel_to_world_values(fx, fy)
                cra.append(float(r)); cdec.append(float(d)); camp.append(2e4)
        cat = Table({'ra': cra, 'dec': cdec, 'psfamp': camp,
                     'psfflux': np.asarray(camp) * psf.flux()})
        psf_hdus = psf.tohdu()
        if not isinstance(psf_hdus, (list, fits.HDUList)):
            psf_hdus = [psf_hdus]
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(cat), fits.ImageHDU(),
                      fits.ImageHDU(), *psf_hdus]).writeto(tmp_path / f'exp{i}_prometheus.fits')
    return files, truth


def _match(objects, truth):
    """Return the index of the object nearest each true star and the separation (arcsec)."""
    obj = SkyCoord(objects['cenra'], objects['cendec'], unit='deg')
    tru = SkyCoord(truth['ra'], truth['dec'], unit='deg')
    idx, sep, _ = tru.match_to_catalog_sky(obj)
    return idx, sep.arcsec


def test_forced_radii_only_for_saturated_stars():
    holes = Table({'x': [50.0], 'y': [40.0], 'rhole': [3.0]})
    radius = saturated.forced_radii(holes, np.array([50.3, 80.0, 50.0]), np.array([40.2, 10.0, 60.0]),
                                    np.array([True, True, False]), 1.0, 3.5, satwing=3.0)
    assert np.allclose(radius, [3.0 + 10.5, 1.0, 1.0])
    assert saturated.forced_radii(holes, np.array([80.0]), np.array([10.0]),
                                  np.array([False]), 1.0, 3.5) == 1.0


def test_forced_fits_saturated_star_wings(tmp_path):
    files, truth = make_exposures(tmp_path)
    objects, meas = forced.forced(files, fitpm=False, satstars=True, maxiter=10, verbose=False)
    assert objects['satstar'].sum() == 1
    idx, sep = _match(objects, truth)
    sat = idx[0]
    assert objects['satstar'][sat]
    assert sep[0] < 0.11 * 0.2                       # within 0.2 px
    # No fragments left: only the saturated star within 0.6" of it.
    near = SkyCoord(objects['cenra'], objects['cendec'], unit='deg').separation(
        SkyCoord(truth['ra'][0], truth['dec'][0], unit='deg')).arcsec < 0.6
    assert near.sum() == 1
    psf = models.PSFGaussian([SIGMA, SIGMA, 0.0], npix=41)
    rows = meas[meas['objindex'] == sat]
    assert len(rows) == len(files)
    flux = np.asarray(rows['amp']) * psf.flux()
    assert np.all(np.abs(flux / SATFLUX - 1) < 0.05)
    # The neighbor is measured well too.
    nrows = meas[meas['objindex'] == idx[1]]
    assert np.all(np.abs(np.asarray(nrows['amp']) * psf.flux() / truth['flux'][1] - 1) < 0.1)


def test_forced_without_satstars_keeps_fragments(tmp_path):
    files, truth = make_exposures(tmp_path)
    objects, meas = forced.forced(files, fitpm=False, maxiter=5, verbose=False)
    near = SkyCoord(objects['cenra'], objects['cendec'], unit='deg').separation(
        SkyCoord(truth['ra'][0], truth['dec'][0], unit='deg')).arcsec < 0.6
    assert near.sum() >= 2


def test_forced_saturated_native_matches_python(tmp_path, monkeypatch):
    """The grouped native kernel calls give the same answer as the Python path."""
    files, truth = make_exposures(tmp_path)
    native, nmeas = forced.forced(files, fitpm=False, satstars=True, maxiter=15, verbose=False)
    for name in ('forced_recenter_f64', 'forced_recenter_f32', 'forced_amplitudes_f64',
                 'forced_amplitudes_f32'):
        monkeypatch.setattr(forced, name, None)
    python, pmeas = forced.forced(files, fitpm=False, satstars=True, maxiter=15, verbose=False)
    sat = np.flatnonzero(native['satstar'])[0]
    a = np.asarray(nmeas['amp'][nmeas['objindex'] == sat])
    b = np.asarray(pmeas['amp'][pmeas['objindex'] == sat])
    assert np.allclose(a, b, rtol=2e-3)
    assert np.allclose(native['cenra'], python['cenra'], atol=1e-3 / 3600)


def test_native_centroid_step_for_very_bright_star():
    """The native kernel must take a centroid step for a very bright star.

    Before Jacobi scaling of the small normal matrix, amplitudes above about
    1e5 failed the Cholesky conditioning test and the step was silently zero.
    """
    from prometheus.forced import _weighted_residual, solve
    psf = models.PSFGaussian([SIGMA, SIGMA, 0.0], npix=41)
    yy, xx = np.indices((80, 80))
    x0, y0, amp0 = 40.3, 39.6, 2.1e5
    signal = np.zeros(yy.shape)
    psf.add(signal, Table({'amp': [amp0], 'x': [x0], 'y': [y0], 'sky': [0.0]}), nocopy=True)
    weights = 1 / (signal + 125)
    start = Table({'amp': [amp0], 'x': [40.5], 'y': [39.5], 'sky': [0.0], 'converged': [False],
                   'dx': [0.0], 'dy': [0.0], 'amp_error': [0.0], 'chisq': [0.0], 'npix': [0]})
    data = signal.copy()
    psf.sub(data, start, nocopy=True)
    out, _ = solve(psf, _weighted_residual(data, weights), start, fitradius=6.0, recenter=True)
    assert abs(out['dx'][0] - (x0 - 40.5)) < 0.02
    assert abs(out['dy'][0] - (y0 - 39.5)) < 0.02
