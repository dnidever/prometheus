"""Validation of the DCR fit on simulated per-visit centroids."""
import numpy as np
import pytest
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from prometheus import dcr

LMC = (80.9, -69.6)


def _jd_at_hour_angle(night_jd, hour_angle, ra, lon=dcr.CTIO[1]):
    gmst = 280.46061837 + 360.98564736629 * (night_jd - 2451545.0)
    now = gmst + lon - ra
    return night_jd + ((hour_angle - now) % 360.0) / 360.98564736629


def simulate(rng, nstar=400, nexp=40, k=None, translation_sigma=5.0, sigma=(2.0, 12.0),
             bands=('g', 'r'), quadratic=None, hour_angle_range=(-3.5, 3.5), ccd_terms=None):
    """Per-visit centroids with injected DCR, motions, translations and noise.

    ccd_terms, {ccd: (east, north)} mas per mag, adds a constant colour
    slope per CCD; each exposure is assigned one of those CCDs at random,
    so a star visits several (as with dithering).
    """
    k = {'g': 50.0, 'r': 12.0} if k is None else k
    quadratic = {} if quadratic is None else quadratic
    refepoch = 2459800.5
    center = SkyCoord(*LMC, unit='deg')
    pos = center.spherical_offsets_by(rng.uniform(-0.8, 0.8, nstar) * u.deg,
                                      rng.uniform(-0.8, 0.8, nstar) * u.deg)
    pm = rng.normal(0, 2.0, (nstar, 2))
    color = rng.uniform(-0.5, 1.7, nstar)
    star_sigma = rng.uniform(*sigma, nstar)
    nights = refepoch + rng.uniform(-3, 3, nexp) * 365.25
    nights = np.floor(nights) + 0.5
    hours = rng.uniform(*hour_angle_range, nexp) * 15.0
    jd = np.array([_jd_at_hour_angle(n, h, LMC[0]) for n, h in zip(nights, hours)])
    exp_band = [bands[j % len(bands)] for j in range(nexp)]
    ccd_names = sorted(ccd_terms) if ccd_terms else ['N4']
    exp_ccd = [ccd_names[i] for i in rng.integers(0, len(ccd_names), nexp)]
    trans = rng.normal(0, translation_sigma, (nexp, 2))
    # Catalog positions start a little off the truth, as forced output would.
    start = pos.spherical_offsets_by(rng.normal(0, 3, nstar) * u.mas,
                                     rng.normal(0, 3, nstar) * u.mas)
    objects = Table({'cenra': start.ra.deg, 'cendec': start.dec.deg})
    objects.meta['refepoch_jd'] = refepoch
    owner = np.repeat(np.arange(nstar), nexp)
    expo = np.tile(np.arange(nexp), nstar)
    years = (jd[expo] - refepoch) / 365.25
    tan_z, zenith = dcr.refraction_geometry(jd[expo], pos.ra.deg[owner], pos.dec.deg[owner])
    k1 = np.array([k[exp_band[j]] for j in expo])
    k2 = np.array([quadratic.get(exp_band[j], 0.0) for j in expo])
    shift = dcr.dcr_shift(color[owner], tan_z, zenith, k1, k2, c0=0.6)
    if ccd_terms:
        const = np.array([ccd_terms[exp_ccd[j]] for j in expo])
        shift = shift + const * (color[owner] - 0.6)[:, None]
    noise = rng.normal(0, 1, (owner.size, 2)) * star_sigma[owner, None]
    total = pm[owner] * years[:, None] + shift + trans[expo] + noise
    visits = pos[owner].spherical_offsets_by(total[:, 0] * u.mas, total[:, 1] * u.mas)
    var = star_sigma[owner]**2
    meas = Table({'objindex': owner, 'imindex': expo, 'jd': jd[expo],
                  'visit_ra': visits.ra.deg, 'visit_dec': visits.dec.deg,
                  'npix': np.full(owner.size, 49),
                  'cov_east_east': var, 'cov_east_north': np.zeros(owner.size),
                  'cov_north_north': var})
    truth = dict(k=k, color=color, translation=trans, bands=exp_band, tan_z=tan_z,
                 zenith=zenith, pm=pm, ccds=exp_ccd)
    return objects, meas, truth


def test_refraction_geometry_directions():
    lat = dcr.CTIO[0]
    # On the meridian, a source south of the zenith has the zenith due north.
    tan_z, zen = dcr.refraction_geometry(0, 0, -69.6, hour_angle=0.0)
    assert np.degrees(np.arctan(tan_z)) == pytest.approx(abs(-69.6 - lat), abs=1e-6)
    np.testing.assert_allclose(zen, [0.0, 1.0], atol=1e-12)
    # West of the meridian (positive hour angle) the zenith lies to the east.
    _, zen = dcr.refraction_geometry(0, 0, -69.6, hour_angle=30.0)
    assert zen[0] > 0 and np.hypot(*zen) == pytest.approx(1.0)
    _, zen = dcr.refraction_geometry(0, 0, -69.6, hour_angle=-30.0)
    assert zen[0] < 0
    # Below the horizon.
    tan_z, _ = dcr.refraction_geometry(0, 0, 60.0, hour_angle=180.0)
    assert np.isnan(tan_z)


def test_refraction_geometry_matches_astropy_altaz():
    from astropy.coordinates import AltAz, EarthLocation
    from astropy.time import Time
    from astropy.utils import iers
    iers.conf.auto_download = False
    site = EarthLocation(lat=dcr.CTIO[0] * u.deg, lon=dcr.CTIO[1] * u.deg, height=2207 * u.m)
    times = Time(2459800.5 + np.array([0.05, 0.12, 0.2, 0.31]), format='jd')
    target = SkyCoord(*LMC, unit='deg')
    try:
        altaz = target.transform_to(AltAz(obstime=times, location=site))
    except Exception as exc:  # pragma: no cover - offline IERS problems
        pytest.skip(f'astropy AltAz unavailable: {exc}')
    tan_z, _ = dcr.refraction_geometry(times.jd, LMC[0], LMC[1])
    expected = np.tan(np.deg2rad(90 - altaz.alt.deg))
    # Precession since J2000 and the missing refraction keep this to ~0.5 deg.
    np.testing.assert_allclose(np.degrees(np.arctan(tan_z)), 90 - altaz.alt.deg, atol=0.5)
    assert np.all(np.isfinite(expected))


def test_fit_dcr_recovers_injected_coefficients():
    rng = np.random.default_rng(21)
    objects, meas, truth = simulate(rng)
    color = truth['color']
    fit = dcr.fit_dcr(objects, meas, color, bands=truth['bands'], c0=0.6)
    assert fit['bands'] == ['g', 'r']
    for b, k1, err in zip(fit['bands'], fit['k1'], fit['k1_err']):
        assert abs(k1 - truth['k'][b]) < 4 * err
        assert err < 1.0
    assert fit['rchisq'] == pytest.approx(1.0, abs=0.05)
    # Translations are recovered up to the gauge (mean and linear trend in time).
    t = fit['translation'] - truth['translation']
    years = (np.array([meas['jd'][meas['imindex'] == j][0] for j in range(len(t))])
             - objects.meta['refepoch_jd']) / 365.25
    design = np.column_stack((np.ones_like(years), years))
    for axis in range(2):
        coef = np.linalg.lstsq(design, t[:, axis], rcond=None)[0]
        assert np.std(t[:, axis] - design @ coef) < 1.0
    # Diagnostics: parallel residual follows k (c - c0) tan z, perpendicular is flat.
    x = fit['dcolor'] * fit['tan_z']
    g = fit['band_index'] == 0
    slope_par = np.polyfit(x[g], fit['parallel'][g], 1)[0]
    slope_perp = np.polyfit(x[g], fit['perpendicular'][g], 1)[0]
    assert slope_par == pytest.approx(truth['k']['g'], rel=0.05)
    assert abs(slope_perp) < 1.0


def test_fit_dcr_pulls_are_calibrated():
    pulls = []
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        objects, meas, truth = simulate(rng, nstar=150, nexp=24)
        fit = dcr.fit_dcr(objects, meas, truth['color'], bands=truth['bands'], c0=0.6,
                          clip=None)
        pulls += [(k1 - truth['k'][b]) / err
                  for b, k1, err in zip(fit['bands'], fit['k1'], fit['k1_err'])]
    pulls = np.array(pulls)
    assert abs(np.mean(pulls)) < 0.5
    assert 0.7 < np.std(pulls) < 1.35


def test_fit_dcr_without_translation_and_quadratic_term():
    rng = np.random.default_rng(8)
    objects, meas, truth = simulate(rng, translation_sigma=0.0, quadratic={'g': -8.0})
    fit = dcr.fit_dcr(objects, meas, truth['color'], bands=truth['bands'], c0=0.6,
                      fit_translation=False, quadratic=True)
    assert fit['translation'] is None
    assert abs(fit['k1'][0] - 50.0) < 4 * fit['k1_err'][0]
    assert abs(fit['k2'][0] + 8.0) < 4 * fit['k2_err'][0]
    assert abs(fit['k2'][1]) < 4 * fit['k2_err'][1]


def test_fit_dcr_clips_outliers_and_handles_missing_inputs():
    rng = np.random.default_rng(4)
    objects, meas, truth = simulate(rng, nstar=200, nexp=30)
    bad = rng.choice(len(meas), 60, replace=False)
    meas['visit_ra'][bad] += 0.5 / 3600 / np.cos(np.deg2rad(LMC[1]))  # 500 mas east
    color = truth['color'].copy()
    color[:10] = np.nan                       # no colour: left out
    meas['cov_east_east'][meas['objindex'] == 10] = np.nan   # no covariance: left out
    fit = dcr.fit_dcr(objects, meas, color, bands=truth['bands'], c0=0.6, clip=5.0)
    assert fit['nclip'] >= 55
    assert fit['nstars'] == 200 - 11
    for b, k1, err in zip(fit['bands'], fit['k1'], fit['k1_err']):
        assert abs(k1 - truth['k'][b]) < 4 * err
    with pytest.raises(ValueError):
        dcr.fit_dcr(objects, meas, color[:5], bands=truth['bands'])
    stripped = meas.copy()
    stripped.remove_column('visit_ra')
    with pytest.raises(ValueError):
        dcr.fit_dcr(objects, stripped, color, bands=truth['bands'])


def test_naive_residual_fit_is_biased_but_joint_fit_is_not():
    # Fitting k to residuals from tracks fitted without DCR loses the part the
    # tracks absorb; the joint solve does not.
    rng = np.random.default_rng(31)
    objects, meas, truth = simulate(rng, nstar=300, nexp=30, bands=('g',),
                                    k={'g': 50.0}, translation_sigma=0.0)
    joint = dcr.fit_dcr(objects, meas, truth['color'], bands=truth['bands'], c0=0.6,
                        fit_translation=False)
    assert abs(joint['k1'][0] - 50.0) < 4 * joint['k1_err'][0]
    # Naive: per-star tracks first, then regress the residual on (c - c0) tan z.
    origin = SkyCoord(objects['cenra'], objects['cendec'], unit='deg')
    visit = SkyCoord(meas['visit_ra'], meas['visit_dec'], unit='deg')
    e, n = origin[meas['objindex']].spherical_offsets_to(visit)
    off = np.column_stack((e.mas, n.mas))
    years = (meas['jd'] - objects.meta['refepoch_jd']) / 365.25
    resid = np.empty_like(off)
    for i in range(len(objects)):
        m = meas['objindex'] == i
        a = np.column_stack((np.ones(m.sum()), years[m]))
        for axis in range(2):
            c = np.linalg.lstsq(a, off[m, axis], rcond=None)[0]
            resid[m, axis] = off[m, axis] - a @ c
    tan_z, zen = dcr.refraction_geometry(meas['jd'], meas['visit_ra'], meas['visit_dec'])
    x = (truth['color'][meas['objindex']] - 0.6) * tan_z
    naive = np.polyfit(x, np.einsum('ni,ni->n', resid, zen), 1)[0]
    assert naive < 0.9 * 50.0


def _image_survey(tmp_path, rng, nstar=36, nexp=12, k=50.0, translation_sigma=3.0,
                  amp=None, pm=None, extra=None):
    """FITS exposures whose star positions carry injected DCR (one band).

    amp and pm, if given, set every star's PSF amplitude and proper motion
    (mas/yr, east and north) instead of random values. extra, if given, is
    a function ``extra(j, years, amps)`` returning an (nstar, 2) array of
    further shifts (east, north; mas) for exposure j.
    """
    from astropy.io import fits
    from astropy.wcs import WCS
    from prometheus import models
    refepoch = 2459800.5
    center = SkyCoord(*LMC, unit='deg')
    side = int(np.ceil(np.sqrt(nstar)))
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    east = ((gx.ravel()[:nstar] - (side - 1) / 2) * 6.5 + rng.uniform(-1, 1, nstar)) * u.arcsec
    north = ((gy.ravel()[:nstar] - (side - 1) / 2) * 6.5 + rng.uniform(-1, 1, nstar)) * u.arcsec
    truth = center.spherical_offsets_by(east, north)
    pm = rng.normal(0, 2.0, (nstar, 2)) if pm is None else np.tile(np.asarray(pm, float), (nstar, 1))
    color = rng.uniform(-0.5, 1.7, nstar)
    amps = rng.uniform(8000, 30000, nstar) if amp is None else np.full(nstar, float(amp))
    nights = np.floor(refepoch + rng.uniform(-3, 3, nexp) * 365.25) + 0.5
    hours = rng.uniform(-3.5, 3.5, nexp) * 15.0
    jd = np.array([_jd_at_hour_angle(n, h, LMC[0]) for n, h in zip(nights, hours)])
    trans = rng.normal(0, translation_sigma, (nexp, 2))
    files = []
    npix = int(side * 6.5 / 0.26) + 40
    for j in range(nexp):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        wcs.wcs.crval = [center.ra.deg, center.dec.deg]
        wcs.wcs.crpix = [npix / 2 + rng.uniform(-3, 3), npix / 2 + rng.uniform(-3, 3)]
        wcs.wcs.cd = 0.26 / 3600 * np.array([[-1.0, 0.0], [0.0, 1.0]])
        header = wcs.to_header()
        from astropy.time import Time
        header['DATE-OBS'] = Time(jd[j], format='jd').isot
        header['EXPTIME'] = 90
        header['FILTER'] = 'r'
        years = (jd[j] - refepoch) / 365.25
        tan_z, zen = dcr.refraction_geometry(jd[j], truth.ra.deg, truth.dec.deg)
        shift = dcr.dcr_shift(color, tan_z, zen, k, c0=0.6) + trans[j]
        total = pm * years + shift
        if extra is not None:
            total = total + extra(j, years, amps)
        sky = truth.spherical_offsets_by(total[:, 0] * u.mas, total[:, 1] * u.mas)
        x, y = wcs.world_to_pixel(sky)
        psf = models.PSFGaussian([3.4, 3.5, 0.0], npix=25)
        signal = np.full((npix, npix), 300.0)
        psf.add(signal, Table({'amp': amps, 'x': x, 'y': y, 'sky': np.zeros(nstar)}), nocopy=True)
        image = rng.poisson(signal) + rng.normal(0.0, 6.0, signal.shape)
        path = tmp_path / f'dcr{j}.fits'
        fits.HDUList([fits.PrimaryHDU(image, header),
                      fits.ImageHDU(np.sqrt(signal + 36.0))]).writeto(path)
        det = Table({'ra': sky.ra.deg, 'dec': sky.dec.deg, 'psfamp': amps,
                     'psfflux': amps * psf.flux()})
        hdus = psf.tohdu()
        hdus = hdus if isinstance(hdus, fits.HDUList) else [hdus]
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(det), fits.ImageHDU(),
                      fits.ImageHDU(), *hdus]).writeto(tmp_path / f'dcr{j}_prometheus.fits')
        files.append(path)
    start = truth.spherical_offsets_by(rng.normal(0, 20, nstar) * u.mas,
                                       rng.normal(0, 20, nstar) * u.mas)
    from astropy.time import Time
    return files, Table({'ra': start.ra.deg, 'dec': start.dec.deg}), \
        Time(refepoch, format='jd'), color


def test_forced_visit_centroids_carry_dcr_end_to_end(tmp_path):
    from prometheus import forced
    rng = np.random.default_rng(17)
    files, master, epoch, color = _image_survey(tmp_path, rng)
    objects, meas = forced.forced(files, mastertab=master, refepoch=epoch, verbose=False,
                                  maxiter=15)
    # The final flux pass resets dra/ddec but keeps the visit centroids.
    assert np.all(meas['dra'] == 0)
    assert np.all(np.isfinite(meas['visit_ra'])) and np.all(np.isfinite(meas['visit_dec']))
    fit = dcr.fit_dcr(objects, meas, color, bands=['r'] * len(files), c0=0.6)
    assert fit['nstars'] == len(color)
    assert abs(fit['k1'][0] - 50.0) < 4 * fit['k1_err'][0]
    assert fit['k1_err'][0] < 5.0
    assert 0.5 < fit['rchisq'] < 2.0


def test_colour_slopes_recovers_slope_with_nuisance_terms():
    rng = np.random.default_rng(5)
    n = 800
    color = rng.uniform(0.0, 2.5, n)
    mag = 17 + 1.2 * color + rng.normal(0, 0.8, n)        # colour-magnitude correlation
    x, y = rng.uniform(0, 2000, (2, n))
    truth = np.array([-12.0, 7.0])
    err = rng.uniform(5, 20, n)
    east = 3 + 0.004 * x + truth[0] * (color - 1) + 2.0 * (mag - 18) + err * rng.normal(size=n)
    north = -5 - 0.002 * y + truth[1] * (color - 1) - 1.0 * (mag - 18) + err * rng.normal(size=n)
    east[:10] += 500                                       # outliers
    fit = dcr.colour_slopes(east, north, err, color, mag=mag, x=x, y=y)
    assert fit['nclip'] >= 10
    pull = (fit['slope'] - truth) / np.sqrt(np.diag(fit['slope_cov']))
    assert np.all(np.abs(pull) < 4)
    assert 0.7 < fit['rchisq'] < 1.4
    quad = dcr.colour_slopes(east, north, err, color, mag=mag, x=x, y=y, quadratic=True)
    assert np.all(np.abs(quad['slope2']) < 4 * np.sqrt(np.diag(quad['slope2_cov'])))


def test_gaia_residual_script_recovers_injected_dcr(tmp_path):
    # End to end through validation/dcr_gaia_residuals.py on synthetic cutouts:
    # catalog positions = Gaia at epoch + k1 (BP-RP - 1) tan z u + shift + noise.
    pytest.importorskip('matplotlib')  # the script writes a summary plot
    import importlib.util, json, pathlib
    from astropy.io import fits
    from astropy.table import Table
    from astropy.time import Time
    from astropy.wcs import WCS
    path = pathlib.Path(__file__).parents[1] / 'validation' / 'dcr_gaia_residuals.py'
    spec = importlib.util.spec_from_file_location('dcr_gaia_residuals', path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    rng = np.random.default_rng(11)
    center = SkyCoord(*LMC, unit='deg')
    nstar = 400
    east = rng.uniform(-200, 200, nstar) * u.arcsec
    north = rng.uniform(-200, 200, nstar) * u.arcsec
    pos = center.spherical_offsets_by(east, north)
    bprp = rng.uniform(0.2, 2.2, nstar)
    gmag = 16 + 1.5 * bprp + rng.uniform(0, 1.5, nstar)
    gaia = Table({'source_id': np.arange(nstar) * 128, 'ra': pos.ra.deg, 'dec': pos.dec.deg,
                  'ra_error': np.full(nstar, 0.1), 'dec_error': np.full(nstar, 0.1),
                  'pmra': rng.normal(1.8, 0.3, nstar), 'pmdec': rng.normal(0.3, 0.3, nstar),
                  'pmra_error': np.full(nstar, 0.1), 'pmdec_error': np.full(nstar, 0.1),
                  'phot_g_mean_mag': gmag, 'phot_bp_mean_mag': gmag + 0.3 * bprp,
                  'phot_rp_mean_mag': gmag - 0.7 * bprp, 'ruwe': np.ones(nstar),
                  'ipd_frac_multi_peak': np.zeros(nstar)})
    gfile = tmp_path / 'gaia.fits'
    gaia.write(gfile)
    k1 = {'g': -40.0, 'r': -10.0}
    cutdir = tmp_path / 'cut'
    cutdir.mkdir()
    for j in range(16):
        band = 'g' if j % 2 == 0 else 'r'
        night = 2457000.5 + 120 * j
        jd = _jd_at_hour_angle(night, rng.uniform(-60, 60), LMC[0])
        tan_z, zen = dcr.refraction_geometry(jd, pos.ra.deg, pos.dec.deg)
        jyear = Time(jd, format='jd').jyear
        full = {name: np.asarray(gaia[name], float) for name in
                ('ra', 'dec', 'pmra', 'pmdec', 'ra_error', 'dec_error', 'pmra_error', 'pmdec_error')}
        gra, gdec, _ = script.gaia_at(full, jyear)
        shift = dcr.dcr_shift(bprp, tan_z, zen, k1[band], c0=1.0) + rng.normal(0, 20, 2)
        noise = rng.normal(0, 8, (nstar, 2))
        moved = SkyCoord(gra, gdec, unit='deg').spherical_offsets_by(
            (shift[:, 0] + noise[:, 0]) * u.mas, (shift[:, 1] + noise[:, 1]) * u.mas)
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        wcs.wcs.crval = [center.ra.deg, center.dec.deg]
        wcs.wcs.crpix = [800, 800]
        wcs.wcs.cd = 0.263 / 3600 * np.array([[-1.0, 0.0], [0.0, 1.0]])
        x, y = wcs.world_to_pixel(moved)
        header = wcs.to_header()
        header['MJD-OBS'] = jd - 2400000.5
        header['EXPTIME'] = 0.0
        header['FILTER'] = band
        header['AIRMASS'] = float(np.sqrt(1 + np.median(tan_z)**2))
        name = cutdir / f'c4d_{j:06d}_000000_ooi_{band}_v1_N4.fits'
        fits.PrimaryHDU(np.zeros((4, 4)), header).writeto(name)
        cat = Table({'ra': moved.ra.deg, 'dec': moved.dec.deg, 'x': x, 'y': y,
                     'x_error': np.full(nstar, 8 / 263.), 'y_error': np.full(nstar, 8 / 263.),
                     'psfmag_error': np.full(nstar, 0.02)})
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(cat)]).writeto(
            str(name).replace('.fits', '_prometheus.fits'))
    out = tmp_path / 'slopes.fits'
    script.main(['measure', '--cutouts', str(cutdir), '--gaia', str(gfile), '--out', str(out)])
    script.main(['summary', str(out), '--outdir', str(tmp_path / 'summary')])
    result = json.loads((tmp_path / 'summary' / 'dcr_summary.json').read_text())
    assert result['nexposures'] == 16
    assert abs(result['tan_z_minus_header']['median']) < 0.01
    for band in ('g', 'r'):
        fit = result['bands'][band]['k1']
        assert abs(fit['value'] - k1[band]) < 4 * fit['error'] + 0.5, band
        assert abs(fit['perpendicular']['slope']) < 4 * fit['perpendicular']['slope_error'] + 0.5
        assert abs(fit['with_intercept']['intercept']) < 4 * fit['with_intercept']['intercept_error'] + 0.5
        assert abs(result['bands'][band]['k2']['value']) < 4 * result['bands'][band]['k2']['error'] + 0.5
    assert abs(result['bands']['g']['direction']['median_angle_diff']) < 5
    assert (tmp_path / 'summary' / 'dcr_gaia_residuals.png').exists()


def test_gaia_residual_script_separates_ccd_colour_terms():
    import importlib.util, pathlib
    from astropy.table import Table
    path = pathlib.Path(__file__).parents[1] / 'validation' / 'dcr_gaia_residuals.py'
    spec = importlib.util.spec_from_file_location('dcr_gaia_residuals', path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    rng = np.random.default_rng(3)
    n, k1 = 300, -9.0
    ccds = np.array(['N1', 'N4', 'S1', 'S9'])
    const = {'N1': (-12.0, 0.0), 'N4': (2.0, 3.0), 'S1': (-15.0, 2.0), 'S9': (8.0, 6.0)}
    which = ccds[rng.integers(0, 4, n)]
    q = rng.uniform(-np.pi / 2, np.pi / 2, n)
    tz = rng.uniform(0.8, 1.6, n)
    err = rng.uniform(1, 4, n)
    c = np.array([const[w] for w in which])
    t = Table({'file': [f'c4d_x_y_ooi_r_v1_{w}.fits' for w in which], 'tan_z': tz,
               'u_east': np.sin(q), 'u_north': np.cos(q), 's_err': err,
               's_east': k1 * tz * np.sin(q) + c[:, 0] + err * rng.normal(size=n),
               's_north': k1 * tz * np.cos(q) + c[:, 1] + err * rng.normal(size=n)})
    fit = script.fit_with_ccd_terms(t)
    assert abs(fit['k'] - k1) < 4 * fit['k_error']
    for name, value, error in zip(fit['ccds'], fit['const'], fit['const_error']):
        assert np.all(np.abs(value - const[name]) < 4 * error + 1e-9), name
    assert 0.6 < fit['chi2_dof_raw'] < 1.5


def test_fit_dcr_fits_and_fixes_per_ccd_colour_terms():
    rng = np.random.default_rng(8)
    terms = {'N1': (12.0, 0.0), 'N9': (-11.0, 4.0), 'S1': (15.0, 1.5), 'N2': (0.5, -2.5)}
    objects, meas, truth = simulate(rng, nstar=500, nexp=48, ccd_terms=terms)
    color, bands, ccds = truth['color'], truth['bands'], truth['ccds']
    # Ignoring the CCD terms biases the fit and leaves excess chi-square.
    plain = dcr.fit_dcr(objects, meas, color, bands=bands, c0=0.6)
    assert plain['rchisq'] > 1.3
    fit = dcr.fit_dcr(objects, meas, color, bands=bands, ccds=ccds, c0=0.6)
    assert fit['rchisq'] == pytest.approx(1.0, abs=0.06)
    for b, k1, err in zip(fit['bands'], fit['k1'], fit['k1_err']):
        assert abs(k1 - truth['k'][b]) < 4 * err, b
    assert len(fit['ccd_groups']) == len(set(zip(bands, ccds)))
    # Terms are relative: compare with the truth minus its mean over the groups.
    true = np.array([terms[c] for _, c in fit['ccd_groups']])
    true -= true.mean(axis=0)
    assert np.all(np.abs(fit['ccd_terms'] - true) < 4 * fit['ccd_terms_err'] + 1e-6)
    assert np.all(fit['ccd_terms_err'] < 1.5)
    # Known terms can be fixed instead of fitted.
    fixed = {(b, c): terms[c] for b, c in set(zip(bands, ccds))}
    held = dcr.fit_dcr(objects, meas, color, bands=bands, ccds=ccds, c0=0.6,
                       fixed_ccd_terms=fixed)
    assert held['ccd_groups'] == [] and held['ccd_terms'].shape == (0, 2)
    assert held['rchisq'] == pytest.approx(1.0, abs=0.06)
    for b, k1, err in zip(held['bands'], held['k1'], held['k1_err']):
        assert abs(k1 - truth['k'][b]) < 4 * err, b
        assert err <= fit['k1_err'][held['bands'].index(b)] * 1.01
    with pytest.raises(ValueError):
        dcr.fit_dcr(objects, meas, color, bands=bands, fixed_ccd_terms=fixed)


def test_visit_shifts_matches_dcr_shift_and_adds_terms():
    """visit_shifts equals dcr_shift plus the CCD color terms and translations.

    A source with no color gets only its exposure's translation, and a
    per-band k1 with no entry for the band raises KeyError.
    """
    rng = np.random.default_rng(3)
    nexp, nobj = 4, 5
    jd = 2459800.5 + np.arange(nexp) * 30.3
    objindex = np.repeat(np.arange(nobj), nexp)
    imindex = np.tile(np.arange(nexp), nobj)
    ra = np.full(objindex.size, LMC[0])
    dec = np.full(objindex.size, LMC[1])
    color = rng.uniform(-0.5, 1.7, nobj)
    color[2] = np.nan
    trans = rng.normal(0, 5, (nexp, 2))
    terms = {('all', 'N4'): (3.0, -2.0)}
    corr = dict(k1={'r': -9.0}, color=color, c0=0.6, translations=trans, ccd_terms=terms)
    shift = dcr.visit_shifts(corr, objindex, imindex, jd[imindex], ra, dec, ['r'] * nexp,
                             ['N4', 'S4', 'N4', 'S4'])
    tan_z, zen = dcr.refraction_geometry(jd[imindex], ra, dec)
    dc = np.nan_to_num(color[objindex] - 0.6)
    expect = dcr.dcr_shift(dc, tan_z, zen, -9.0) + trans[imindex]
    on_n4 = np.isin(imindex, [0, 2])
    expect[on_n4] += np.array([3.0, -2.0]) * dc[on_n4, None]
    assert np.allclose(shift, expect)
    # No color: only the translation.
    assert np.allclose(shift[objindex == 2], trans[imindex[objindex == 2]])
    with pytest.raises(KeyError):
        dcr.visit_shifts(dict(corr, k1={'g': 1.0}), objindex, imindex, jd[imindex], ra, dec,
                         ['r'] * nexp, ['N4'] * nexp)


def test_forced_dcr_option_removes_refraction_from_tracks(tmp_path):
    """forced(dcr=...) removes injected DCR from the fitted motions.

    Stars with injected DCR and no motion: without the correction the fitted
    motions follow color; with the injected k1 passed to forced(dcr=...)
    they are flat, while the measured (refracted) centroids still give back
    k1 through fit_dcr.
    """
    from prometheus import forced
    k = 50.0
    rng = np.random.default_rng(23)
    files, master, epoch, color = _image_survey(tmp_path, rng, nstar=36, nexp=14, k=k,
                                                translation_sigma=0.0, pm=(0.0, 0.0))
    opts = dict(mastertab=master, refepoch=epoch, verbose=False, maxiter=15)
    plain, _ = forced.forced(files, **opts)
    fixed, meas = forced.forced(files, dcr=dict(k1=k, color=color, c0=0.6), **opts)
    assert {'dcr_east', 'dcr_north'}.issubset(meas.colnames)
    assert np.all(np.isfinite(fixed['dcr_color']))
    assert fixed.meta['dcr_k1'] == k

    def color_slope(t):
        """Slope of the fitted (pmRA, pmDec) against color, in mas/yr per mag."""
        pm = np.column_stack((t['cenpmra'], t['cenpmdec']))
        M = np.column_stack((np.ones(len(color)), color))
        return np.linalg.lstsq(M, pm, rcond=None)[0][1]

    def rms(t):
        """Root-mean-square fitted proper motion, in mas/yr."""
        return np.sqrt(np.mean(np.asarray(t['cenpmra'])**2 + np.asarray(t['cenpmdec'])**2))

    before, after = color_slope(plain), color_slope(fixed)
    # The random hour angles leave a color-dependent drift in the plain fit.
    assert np.hypot(*before) > 5 * np.hypot(*after)
    assert rms(fixed) < 0.5 * rms(plain)
    # The measured (refracted) centroids still carry the DCR for fit_dcr.
    fit = dcr.fit_dcr(fixed, meas, color, bands=['r'] * len(files), c0=0.6)
    assert abs(fit['k1'][0] - k) < 4 * fit['k1_err'][0]
