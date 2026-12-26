"""Regression tests for bugs found in the v2.2.6 review (see REVIEW.md)."""
import numpy as np
import pytest

from prometheus import forced, leastsquares
from test_forced_multi_epoch import make_mock_exposures


def test_affine_projection_survives_frozen_sources(tmp_path, monkeypatch):
    from prometheus._forced_wcs import project_forced_coordinates
    if project_forced_coordinates is None:
        pytest.skip("Native WCS evaluation is unavailable")
    files, master, epoch, *_ = make_mock_exposures(tmp_path, False)
    fit_exposure = forced._fit_exposure

    def keep_one_active(info, store, index, objects, rows, refepoch, *, recenter, **kwargs):
        fit_exposure(info, store, index, objects, rows, refepoch, recenter=recenter, **kwargs)
        if recenter:
            rows['damp'][rows['objindex'] == 0] = np.inf

    monkeypatch.setattr(forced, '_fit_exposure', keep_one_active)
    options = dict(mastertab=master, refepoch=epoch, verbose=False, maxiter=12)
    affine, affine_meas = forced.forced(files, projection_mode='affine', **options)
    exact, exact_meas = forced.forced(files, **options)
    assert affine.meta['projection_exposures'] == len(files)
    for column in ('cenra', 'cendec'):
        np.testing.assert_allclose(affine[column], exact[column], atol=1e-7)
    np.testing.assert_allclose(affine_meas['flux'], exact_meas['flux'], rtol=1e-3)


def test_inverse_of_singular_matrix_warns_instead_of_debugger():
    # Two identical columns: J^T J is exactly singular but has no zero diagonal.
    hess = np.array([[2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    with pytest.warns(RuntimeWarning, match='pseudo-inverse'):
        inv = leastsquares.inverse(hess.copy())
    np.testing.assert_allclose(inv, np.linalg.pinv(hess))
    jac = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    with pytest.warns(RuntimeWarning):
        cov = leastsquares.jac_covariance(jac, np.array([0.1, -0.1, 0.05]))
    assert np.all(np.isfinite(cov))


def test_ccddata_empty_slice_raises():
    from prometheus.ccddata import CCDData
    image = CCDData(np.ones((10, 12)), error=np.ones((10, 12)))
    with pytest.raises(IndexError):
        image[20:30, 0:5]


def _rewrite(path, data=None, error=None):
    from astropy.io import fits
    with fits.open(path) as hdus:
        image = hdus[0].data.astype(float) if data is None else data
        noise = hdus[1].data.astype(float) if error is None else error
        header = hdus[0].header
    fits.HDUList([fits.PrimaryHDU(image, header), fits.ImageHDU(noise)]).writeto(
        path, overwrite=True)


def test_forced_flux_ignores_dead_pixels(tmp_path):
    from astropy.io import fits
    files, master, epoch, years, truth, pm, pixels, expected_amp = make_mock_exposures(tmp_path)
    options = dict(mastertab=master, refepoch=epoch, verbose=False, maxiter=8)
    _, clean = forced.forced(files, **options)
    # Kill a 3x3 patch beside the core of source 2 in exposure 0: zero data
    # and infinite error, as a dead or masked region would appear.
    with fits.open(files[0]) as hdus:
        data, error = hdus[0].data.astype(float), hdus[1].data.astype(float)
    x, y = np.rint(pixels[2]).astype(int)
    data[y - 1:y + 2, x + 1:x + 4] = 0.0
    error[y - 1:y + 2, x + 1:x + 4] = np.inf
    _rewrite(files[0], data, error)
    _, damaged = forced.forced(files, **options)
    row = (damaged['imindex'] == 0) & (damaged['objindex'] == 2)
    np.testing.assert_allclose(damaged['flux'][row], clean['flux'][row], rtol=0.03)


def test_forced_is_invariant_to_image_units(tmp_path):
    from astropy.io import fits
    files, master, epoch, *_ = make_mock_exposures(tmp_path)
    options = dict(mastertab=master, refepoch=epoch, verbose=False, maxiter=8)
    counts, counts_meas = forced.forced(files, **options)
    scale = 1e-3   # e.g. counts -> calibrated flux units with sigma << 1
    for file in files:
        with fits.open(file) as hdus:
            data, error = hdus[0].data.astype(float), hdus[1].data.astype(float)
        _rewrite(file, data * scale, error * scale)
        # The companion PSF/catalog amplitudes only seed the fit.
    scaled, scaled_meas = forced.forced(files, **options)
    for column in ('cenra', 'cendec'):
        np.testing.assert_allclose(scaled[column], counts[column], rtol=0, atol=1e-8)
    np.testing.assert_allclose(scaled_meas['flux'], counts_meas['flux'] * scale, rtol=2e-3)
    np.testing.assert_allclose(scaled_meas['fluxerr'], counts_meas['fluxerr'] * scale, rtol=2e-3)


@pytest.mark.parametrize('weighting', ['centroid', 'snr'])
def test_proper_motion_uncertainties_are_calibrated(weighting):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    from astropy.time import Time
    rng = np.random.default_rng(5)
    epoch = Time('2022-01-01')
    years = np.linspace(-5, 5, 12)
    sigma = np.array([3.0, 5.0])   # mas, east and north per visit
    center = SkyCoord(76.1, -69.3, unit='deg')
    pulls = []
    for trial in range(300):
        motion = rng.normal(0, 5, 2)
        offsets = years[:, None] * motion + rng.normal(0, 1, (12, 2)) * sigma
        visits = center.spherical_offsets_by(offsets[:, 0] * u.mas, offsets[:, 1] * u.mas)
        meas = Table(dict(
            npix=np.full(12, 15), amp=np.full(12, 100.), amp_error=np.ones(12),
            ra=visits.ra.deg, dec=visits.dec.deg, dra=np.zeros(12), ddec=np.zeros(12),
            objindex=np.zeros(12, dtype=int), jd=epoch.jd + 365.25 * years,
            chisq=np.ones(12), cov_east_east=np.full(12, sigma[0]**2),
            cov_east_north=np.zeros(12), cov_north_north=np.full(12, sigma[1]**2)))
        obj = Table(dict(cenra=[center.ra.deg], cendec=[center.dec.deg],
                         cenpmra=[0.], cenpmdec=[0.], pm_fitted=[False], chisq=[0.]))
        forced.update_object(obj, meas, [np.arange(12)], epoch, fitpm=True,
                             weighting=weighting)
        err = np.array([obj['cenpmraerr'][0], obj['cenpmdecerr'][0]])
        assert np.all(np.isfinite(err)) and np.all(err > 0)
        pulls.append((np.array([obj['cenpmra'][0], obj['cenpmdec'][0]]) - motion) / err)
    pulls = np.array(pulls)
    # Unit-variance pulls (snr weighting estimates the scatter, so allow more slack).
    np.testing.assert_allclose(pulls.std(axis=0), 1.0, atol=0.12)


def test_average_photometry_is_flux_weighted_mean():
    from astropy.table import Table
    mags = np.array([20.0, 21.0, 20.5])
    magerr = np.array([0.02, 0.05, 0.03])
    meas = Table(dict(objid=[1, 1, 1], mag=mags, magerr=magerr))
    objects = Table(dict(objid=[1]))
    info = [dict(filter='r', startmeas=k, nmeas=1) for k in range(3)]
    out = forced.average_photometry(objects, meas, [np.arange(3)], info)
    flux = 10**(-0.4 * mags)
    ferr = flux * magerr / 1.0857362
    w = 1 / ferr**2
    mean = np.sum(w * flux) / np.sum(w)
    np.testing.assert_allclose(out['rmag'][0], -2.5 * np.log10(mean), atol=1e-10)
    np.testing.assert_allclose(out['rmagerr'][0], 1.0857362 * np.sqrt(1 / w.sum()) / mean,
                               rtol=1e-6)
    assert mags.min() < out['rmag'][0] < mags.max()


@pytest.mark.parametrize('method', ['qr', 'svd', 'cholesky', 'lu'])
def test_jac_solve_uses_inverse_variance_weights(method):
    rng = np.random.default_rng(3)
    jac = rng.normal(size=(60, 3))
    resid = rng.normal(size=60)
    ivar = rng.uniform(0.1, 10.0, size=60)
    expected = np.linalg.solve(jac.T @ (ivar[:, None] * jac), jac.T @ (ivar * resid))
    np.testing.assert_allclose(leastsquares.jac_solve(jac, resid, method=method, weight=ivar),
                               expected, rtol=1e-9, atol=1e-12)


def _astrometry_inputs(cov_ee, cov_en, cov_nn, amp_error=None):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    from astropy.time import Time
    epoch = Time('2022-01-01')
    years = np.array([-2., -1., 0., 1., 2.])
    motion = np.array([12., -9.])
    center = SkyCoord(76.1, -69.3, unit='deg')
    offsets = years[:, None] * motion + [30., -20.]
    visits = center.spherical_offsets_by(offsets[:, 0] * u.mas, offsets[:, 1] * u.mas)
    meas = Table(dict(
        npix=np.full(5, 15), amp=np.full(5, 100.),
        amp_error=np.ones(5) if amp_error is None else amp_error,
        ra=visits.ra.deg, dec=visits.dec.deg, dra=np.zeros(5), ddec=np.zeros(5),
        objindex=np.zeros(5, dtype=int), jd=epoch.jd + 365.25 * years,
        chisq=np.ones(5), cov_east_east=cov_ee, cov_east_north=cov_en,
        cov_north_north=cov_nn))
    obj = Table(dict(cenra=[center.ra.deg], cendec=[center.dec.deg],
                     cenpmra=[0.], cenpmdec=[0.], pm_fitted=[False], chisq=[0.]))
    return obj, meas, epoch, motion


@pytest.mark.parametrize('bad', [
    # Correlation 1 to double precision: passes xx*yy > xy**2, yet
    # np.linalg.cholesky raises "Matrix is not positive definite".
    (2.498590729591245, 7.755261509805693, 24.071201567018104),
    # xx*yy overflows to inf, which the old check accepted.
    (1.2043129552710198e+238, 1.087386047503691e+144, 9.818115890313652e+49),
    # Zero and NaN entries.
    (0.0, 0.0, 1.0),
    (np.nan, 0.0, 1.0),
], ids=['unit-correlation', 'overflow', 'zero', 'nan'])
def test_update_object_survives_degenerate_visit_covariance(bad):
    good = (1.0, 0.5, 2.0)
    cov = [np.array([good[k]] * 4 + [bad[k]]) for k in range(3)]
    obj, meas, epoch, motion = _astrometry_inputs(*cov)
    forced.update_object(obj, meas, [np.arange(5)], epoch, fitpm=True, weighting='centroid')
    # The degenerate visit is dropped; the other four still give a GLS fit.
    assert obj['astrom_flag'][0] == forced.ASTROM_FIT
    assert obj['pm_fitted'][0]
    np.testing.assert_allclose([obj['cenpmra'][0], obj['cenpmdec'][0]], motion, atol=0.05)
    assert np.isfinite(obj['cenpmraerr'][0]) and obj['astrom_ndof'][0] == 4


def test_update_object_falls_back_to_snr_then_keeps_position(monkeypatch):
    # All covariances singular (perfectly correlated): fall back to S/N weights.
    obj, meas, epoch, motion = _astrometry_inputs(np.ones(5), np.ones(5), np.ones(5))
    forced.update_object(obj, meas, [np.arange(5)], epoch, fitpm=True, weighting='centroid')
    assert obj['astrom_flag'][0] == forced.ASTROM_SNR_FALLBACK
    assert obj['pm_fitted'][0]
    np.testing.assert_allclose([obj['cenpmra'][0], obj['cenpmdec'][0]], motion, atol=0.05)

    # The Cholesky factor itself fails and there are no S/N weights: keep the
    # previous position and motion, report no errors and flag the source.
    obj, meas, epoch, _ = _astrometry_inputs(np.ones(5), np.full(5, .5), np.full(5, 2.),
                                             amp_error=np.full(5, np.nan))
    obj['cenpmra'][0] = 3.0
    before = (obj['cenra'][0], obj['cendec'][0])

    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError('Matrix is not positive definite')

    monkeypatch.setattr(np.linalg, 'cholesky', broken)
    forced.update_object(obj, meas, [np.arange(5)], epoch, fitpm=True, weighting='centroid')
    assert obj['astrom_flag'][0] == forced.ASTROM_NOT_UPDATED
    assert not obj['pm_fitted'][0]
    assert (obj['cenra'][0], obj['cendec'][0]) == before and obj['cenpmra'][0] == 3.0
    for name in ('cenraerr', 'cendecerr', 'cenpmraerr', 'cenpmdecerr', 'astrom_rchisq'):
        assert np.isnan(obj[name][0])


def _track(rng, nvisit=12, sigma=(1.0, 1.0), jitter=0.0, outlier=None):
    """Simulated visits on a linear track: per-visit centroid error sigma,
    extra per-exposure (WCS) jitter, and optional outlier (index, offset)."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    from astropy.time import Time
    epoch = Time('2022-01-01')
    years = np.linspace(-5, 5, nvisit)
    sigma = np.asarray(sigma, dtype=float)
    center = SkyCoord(76.1, -69.3, unit='deg')
    motion = rng.normal(0, 5, 2)
    offsets = (years[:, None] * motion + rng.normal(0, 1, (nvisit, 2)) * sigma
               + rng.normal(0, 1, (nvisit, 2)) * jitter)
    if outlier is not None:
        offsets[outlier[0]] += outlier[1]
    visits = center.spherical_offsets_by(offsets[:, 0] * u.mas, offsets[:, 1] * u.mas)
    meas = Table(dict(
        npix=np.full(nvisit, 15), amp=np.full(nvisit, 100.), amp_error=np.ones(nvisit),
        ra=visits.ra.deg, dec=visits.dec.deg, dra=np.zeros(nvisit), ddec=np.zeros(nvisit),
        objindex=np.zeros(nvisit, dtype=int), jd=epoch.jd + 365.25 * years,
        chisq=np.ones(nvisit), cov_east_east=np.full(nvisit, sigma[0]**2),
        cov_east_north=np.zeros(nvisit), cov_north_north=np.full(nvisit, sigma[1]**2)))
    obj = Table(dict(cenra=[center.ra.deg], cendec=[center.dec.deg],
                     cenpmra=[0.], cenpmdec=[0.], pm_fitted=[False], chisq=[0.]))
    return obj, meas, epoch, motion


def _pm(obj):
    return np.array([obj['cenpmra'][0], obj['cenpmdec'][0]])


def test_astrometric_floor_calibrates_errors_with_wcs_jitter():
    rng = np.random.default_rng(11)
    pulls = {0.0: [], 8.0: []}
    for trial in range(300):
        obj, meas, epoch, motion = _track(rng, sigma=(1.0, 1.0), jitter=8.0)
        for floor in pulls:
            trial_obj = obj.copy()
            forced.update_object(trial_obj, meas, [np.arange(12)], epoch, fitpm=True,
                                 astrometric_floor_mas=floor)
            err = np.array([trial_obj['cenpmraerr'][0], trial_obj['cenpmdecerr'][0]])
            pulls[floor].append((_pm(trial_obj) - motion) / err)
            if floor:
                assert abs(trial_obj['astrom_rchisq'][0] - 1) < 1.5
    # Formal errors without the floor are ~8x too small; with it they are calibrated.
    assert np.std(pulls[0.0]) > 5
    np.testing.assert_allclose(np.std(pulls[8.0], axis=0), 1.0, atol=0.12)


@pytest.mark.parametrize('weighting', ['centroid', 'snr'])
def test_astrometry_clip_rejects_single_bad_visit(weighting):
    rng = np.random.default_rng(12)
    obj, meas, epoch, motion = _track(rng, sigma=(2.0, 2.0), outlier=(11, [150., -90.]))
    plain = obj.copy()
    forced.update_object(plain, meas, [np.arange(12)], epoch, fitpm=True, weighting=weighting)
    clipped = obj.copy()
    forced.update_object(clipped, meas, [np.arange(12)], epoch, fitpm=True,
                         weighting=weighting, astrometry_clip=5.0)
    # The outlier drags the unclipped motion by several mas/yr.
    assert np.max(np.abs(_pm(plain) - motion)) > 3
    err = np.array([clipped['cenpmraerr'][0], clipped['cenpmdecerr'][0]])
    assert np.all(np.abs(_pm(clipped) - motion) < 4 * err)
    assert clipped['astrom_nclip'][0] == 1
    np.testing.assert_array_equal(meas['astrom_used'], np.arange(12) != 11)
    assert clipped['astrom_ndof'][0] == 2 * 11 - 4


def test_astrometry_clip_keeps_clean_visits_with_underestimated_covariance():
    rng = np.random.default_rng(13)
    nclip = 0
    for trial in range(100):
        # True scatter 10x the reported centroid errors: robust scaling must
        # stop the clip from rejecting good visits.
        obj, meas, epoch, _ = _track(rng, sigma=(0.2, 0.2), jitter=2.0)
        forced.update_object(obj, meas, [np.arange(12)], epoch, fitpm=True,
                             astrometry_clip=5.0)
        nclip += obj['astrom_nclip'][0]
    assert nclip <= 3


def test_forced_accepts_floor_and_clip(tmp_path):
    files, master, epoch, *_ = make_mock_exposures(tmp_path)
    options = dict(mastertab=master, refepoch=epoch, verbose=False, maxiter=8)
    with pytest.raises(ValueError):
        forced.forced(files, astrometric_floor_mas=-1, **options)
    with pytest.raises(ValueError):
        forced.forced(files, astrometry_clip=0, **options)
    plain, _ = forced.forced(files, **options)
    objects, meas = forced.forced(files, astrometric_floor_mas=2.0, astrometry_clip=5.0,
                                  **options)
    assert objects.meta['astrometric_floor_mas'] == 2.0
    assert objects.meta['astrometry_clip'] == 5.0
    assert np.all(meas['astrom_used']) and np.all(objects['astrom_nclip'] == 0)
    assert np.all(objects['cenpmraerr'] > plain['cenpmraerr'])
    from astropy.coordinates import SkyCoord
    a = SkyCoord(plain['cenra'], plain['cendec'], unit='deg')
    b = SkyCoord(objects['cenra'], objects['cendec'], unit='deg')
    assert np.max(a.separation(b).mas) < 5


def test_relative_tolerance_lets_jittering_sources_converge(tmp_path):
    # Absolute tolerances far below any source's uncertainty stand in for
    # faint, crowded sources: the noiseless mock only meets them once the fit
    # has settled to rounding level, after maxiter here. The error-relative tolerance accepts sub-sigma changes.
    files, master, epoch, *_ = make_mock_exposures(tmp_path)
    options = dict(mastertab=master, refepoch=epoch, verbose=False, maxiter=8,
                   position_tolerance=1e-9, flux_tolerance=1e-12)
    with pytest.raises(ValueError):
        forced.forced(files, relative_tolerance=0, **options)
    with pytest.raises(ValueError):
        forced.forced(files, relative_tolerance=np.nan, **options)
    strict, _ = forced.forced(files, **options)
    assert not np.any(strict['converged'])
    assert np.all(strict['niter'] == options['maxiter'])
    relaxed, _ = forced.forced(files, relative_tolerance=0.1, **options)
    assert relaxed.meta['relative_tolerance'] == 0.1
    assert strict.meta['relative_tolerance'] is None
    assert np.all(relaxed['converged'])
    assert np.all(relaxed['niter'] < options['maxiter'])
    # The early stop does not move anything by more than a small fraction of sigma.
    from astropy.coordinates import SkyCoord
    a = SkyCoord(strict['cenra'], strict['cendec'], unit='deg')
    b = SkyCoord(relaxed['cenra'], relaxed['cendec'], unit='deg')
    sigma = np.hypot(relaxed['cenraerr'], relaxed['cendecerr'])
    assert np.all(a.separation(b).mas < 0.5 * sigma)


def test_position_sigma_ignores_missing_errors():
    from astropy.table import Table
    tab = Table({'cenraerr': [3., np.nan, 3.], 'cendecerr': [4., 1., 4.],
                 'cenpmraerr': [np.nan, 1., 0.], 'cenpmdecerr': [np.nan, 1., 1.]})
    sigma = forced._position_sigma(tab, 2.0)
    assert sigma[0] == pytest.approx(5.0)
    assert sigma[1] == 0.0
    assert sigma[2] == pytest.approx(np.hypot(5.0, 2.0))


def test_relative_tolerance_off_matches_default(tmp_path):
    files, master, epoch, *_ = make_mock_exposures(tmp_path)
    options = dict(mastertab=master, refepoch=epoch, verbose=False, maxiter=8)
    a, am = forced.forced(files, **options)
    b, bm = forced.forced(files, relative_tolerance=None, **options)
    for name in ('cenra', 'cendec', 'cenpmra', 'cenpmdec', 'niter'):
        assert np.array_equal(a[name], b[name])
    assert np.array_equal(am['amp'], bm['amp'])


# --- Source-level step control, position prior, low-S/N hold, sweep log ---

def _single_star(offset):
    from astropy.table import Table
    from prometheus import models
    from prometheus.ccddata import CCDData
    psf = models.PSFGaussian([1.3, 1.4, 0.1], npix=15)
    y, x = np.mgrid[:30, :30]
    truth = (500., 15.0 + offset[0], 14.0 + offset[1])
    data = psf(x, y, list(truth))
    cat = Table({"x": [15.0], "y": [14.0], "amp": [0.], "sky": [0.],
                 "converged": [False], "amp_error": [0.], "dx": [0.], "dy": [0.],
                 "chisq": [0.], "npix": [0], "cov_xx": [np.nan], "cov_xy": [np.nan],
                 "cov_yy": [np.nan]})
    image = CCDData(data, error=np.full_like(data, 0.5))
    _ = image.sky
    return psf, image, cat, truth


def test_raw_kernel_reports_unlimited_step_and_fixed_position_amplitude():
    if forced.forced_recenter_raw_f64 is None:
        pytest.skip("C++ raw forced kernel is unavailable")
    offset = (0.9, -0.7)
    psf, image, cat, truth = _single_star(offset)
    limited, _ = forced._solve_native(psf, image.copy(), cat, 4.0, True)
    psf, image, cat, truth = _single_star(offset)
    raw, _ = forced._solve_native(psf, image.copy(), cat, 4.0, True, raw_steps=True)
    psf, image, cat, truth = _single_star(offset)
    fixed, _ = forced._solve_native(psf, image.copy(), cat, 4.0, False)
    assert abs(limited['dx'][0]) <= 0.5 + 1e-12 and abs(limited['dy'][0]) <= 0.5 + 1e-12
    assert abs(raw['dx'][0]) > 0.5
    assert abs(raw['dx'][0] - offset[0]) < abs(limited['dx'][0] - offset[0])
    assert abs(raw['dy'][0] - offset[1]) < abs(limited['dy'][0] - offset[1])
    # The amplitude goes with the residual model at the catalog position.
    assert raw['amp'][0] == pytest.approx(fixed['amp'][0], rel=1e-10)
    assert raw['cov_xx'][0] > 0 and raw['cov_yy'][0] > 0


def test_raw_kernel_pairs_trial_and_reference_chisq_on_one_box():
    # Source steps are judged by the chi-square at the trial and at the
    # reference position over one box in one residual image. A box that
    # follows the trial position swaps pixel rows in and out, and the jump
    # hid faint sources' improvements (frozen proper motions in LMC tests).
    if forced.forced_recenter_raw_f64 is None:
        pytest.skip("C++ raw forced kernel is unavailable")
    from astropy.table import Table
    from prometheus import groupfit_cpp, models
    rng = np.random.default_rng(1)
    psf = models.PSFGaussian([3.4, 3.5, 0.0], npix=25)
    signal = np.full((61, 61), 300.0)
    psf.add(signal, Table({'amp': [300.0], 'x': [30.3], 'y': [30.2], 'sky': [0.0]}), nocopy=True)
    image = rng.poisson(signal) + rng.normal(0, 6, signal.shape) - 300.0
    weights = 1 / (signal + 36)
    psf_type, osamp, lookup = groupfit_cpp.native_psf(psf, forced.forced_bilinear_lookup)
    trial, ref, own = [], [], []
    for shift in np.linspace(-0.9, 0.9, 19):
        _, out = forced.forced_recenter_raw_f64(
            image.copy(), weights, np.array([30.3 + shift]), np.array([30.2]), np.zeros(1),
            np.array([0]), psf.fwhm(), psf_type, psf.params, psf.radius, osamp, *lookup,
            reference_x=np.array([30.3]), reference_y=np.array([30.2]))
        trial.append(out[0, 9])
        ref.append(out[0, 10])
        own.append(out[0, 2] * out[0, 3])
    trial, ref, own = map(np.asarray, (trial, ref, own))
    np.testing.assert_allclose(ref, ref[9], rtol=1e-10)    # independent of the trial
    assert trial[9] == pytest.approx(ref[9], rel=1e-10)    # same position, same value
    assert np.argmin(trial) in (9, 10)                      # minimum near the truth
    curvature = np.diff(trial, 2)
    assert np.all(curvature > 0) and curvature.max() < 3 * np.median(curvature)
    assert np.abs(np.diff(own, 2)).max() > 5 * np.median(curvature)    # the old jumps
    with pytest.raises(ValueError):
        forced.forced_recenter_raw_f64(
            image.copy(), weights, np.array([30.3]), np.array([30.2]), np.zeros(1),
            np.array([0]), psf.fwhm(), psf_type, psf.params, psf.radius, osamp, *lookup,
            reference_x=np.array([30.3, 1.0]), reference_y=np.array([30.2, 1.0]))


def test_forced_source_steps_recover_low_snr_proper_motion(tmp_path):
    # Faint sources start at zero proper motion. Source-level steps must
    # reach the same motions as per-visit steps rather than stalling near
    # the start (LMC regression: faint motions stayed at 0.0).
    from test_dcr import _image_survey
    files, master, epoch, _ = _image_survey(
        tmp_path, np.random.default_rng(0), nstar=25, nexp=12, k=0.0,
        translation_sigma=0.0, amp=50.0, pm=(40.0, -24.0))
    options = dict(mastertab=master, refepoch=epoch, verbose=False, maxiter=30)
    visit, _ = forced.forced(files, **options)
    source, meas = forced.forced(files, step_control='source', **options)
    assert np.median(source['astrom_snr']) < 60 and np.all(source['pm_fitted'])
    assert not set(forced._STEP_CHISQ) & set(meas.colnames)
    for name in ('cenpmra', 'cenpmdec'):
        pull = (source[name] - visit[name]) / visit[name + 'err']
        assert abs(np.mean(pull)) < 0.25, name
    assert abs(np.mean(source['cenpmra']) - 40.0) < 3 * np.median(source['cenpmraerr']) / 5
    assert abs(np.mean(source['cenpmdec']) + 24.0) < 3 * np.median(source['cenpmdecerr']) / 5
    assert np.median(source['niter']) <= 12


def _steps_table(n=2):
    from astropy.table import Table
    return Table({'cenra': np.full(n, 10.0), 'cendec': np.full(n, -60.0),
                  'cenpmra': np.zeros(n), 'cenpmdec': np.zeros(n)})


def _chi2_meas(trial, ref=10.0):
    """One visit per source with its trial and reference step chi-squares."""
    from astropy.table import Table
    trial = np.asarray(trial, float)
    return Table({'objindex': np.arange(len(trial)), 'npix': np.ones(len(trial), int),
                  forced._STEP_CHISQ[0]: trial,
                  forced._STEP_CHISQ[1]: np.broadcast_to(np.asarray(ref, float), trial.shape)})


def test_source_steps_limit_and_reject():
    from astropy.coordinates import SkyCoord
    objects = _steps_table()
    steps = forced._SourceSteps(objects, 100.0, 2.0)
    fit_now = np.ones(2, dtype=bool)
    assert not np.any(steps.review(objects, _chi2_meas([10., 10.]), fit_now))
    base = objects.copy()
    origin = SkyCoord(10.0, -60.0, unit='deg')
    far = origin.spherical_offsets_by(400 * u_mas(), 0 * u_mas())
    objects['cenra'][0], objects['cendec'][0] = far.ra.deg, far.dec.deg   # 400 mas move
    objects['cenpmra'][1] = 10.0                                         # 20 mas over span
    limited = steps.limit(base, objects, fit_now)
    assert list(limited) == [True, False]
    moved = SkyCoord(objects['cenra'], objects['cendec'], unit='deg')
    assert moved[0].separation(origin).mas == pytest.approx(100.0, rel=1e-6)
    assert objects['cenpmra'][1] == pytest.approx(10.0)
    # Source 0 got worse, source 1 better: only source 0 is halved back.
    rejected = steps.review(objects, _chi2_meas([12., 9.]), fit_now)
    assert list(rejected) == [True, False]
    moved = SkyCoord(objects['cenra'], objects['cendec'], unit='deg')
    assert moved[0].separation(origin).mas == pytest.approx(50.0, rel=1e-6)
    assert steps.limit_mas[0] == pytest.approx(50.0)
    # Three more rises: 25, 12.5, then undone back to the accepted track.
    for expected in (25.0, 12.5, 0.0):
        steps.review(objects, _chi2_meas([12., 9.]), fit_now)
        moved = SkyCoord(objects['cenra'], objects['cendec'], unit='deg')
        assert moved[0].separation(origin).mas == pytest.approx(expected, abs=1e-6)
    # With no move left, a rise is not a rejection; acceptance regrows the limit.
    assert not steps.review(objects, _chi2_meas([12., 9.]), fit_now)[0]
    assert steps.limit_mas[0] == pytest.approx(2 * 100.0 / 16)
    # Rounding-level rises are not rejections.
    objects['cenpmra'][1] = 1.0
    steps.limit(objects.copy(), objects, fit_now)
    assert not np.any(steps.review(objects, _chi2_meas([12., 9.0 + 1e-6], [12., 9.0]), fit_now))


def u_mas():
    import astropy.units as u
    return u.mas


def test_gls_prior_pulls_position_and_keeps_visit_ndof():
    rng = np.random.default_rng(5)
    years = np.linspace(-2, 2, 8)
    offsets = rng.normal(0, 1.0, (8, 2)) + np.array([30.0, -20.0])
    cov = np.broadcast_to(np.eye(2), (8, 2, 2)).copy()
    plain = forced._gls_astrometry(offsets, years, cov, True)
    weak = forced._gls_astrometry(offsets, years, cov, True, ((0.0, 0.0), 1e4))
    strong = forced._gls_astrometry(offsets, years, cov, True, ((0.0, 0.0), 1e-3))
    np.testing.assert_allclose(weak[0], plain[0], atol=1e-3)
    np.testing.assert_allclose(strong[0], (0.0, 0.0), atol=1e-3)
    assert plain[3] == weak[3] == strong[3] == 2 * 8 - 4
    assert np.all(np.diag(strong[2])[:2] < np.diag(plain[2])[:2])


def test_update_object_prior_pulls_toward_master():
    from test_review_regressions import _track
    rng = np.random.default_rng(3)
    obj, meas, epoch, _ = _track(rng, sigma=(5.0, 5.0), jitter=0.0)
    obj['cenra0'] = obj['cenra']
    obj['cendec0'] = obj['cendec']
    # Shift every visit 60 mas east of the master position.
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    base = SkyCoord(meas['ra'] + meas['dra'], meas['dec'] + meas['ddec'], unit='deg')
    shifted = base.spherical_offsets_by(60 * u.mas, 0 * u.mas)
    meas['dra'] = shifted.ra.deg - meas['ra']
    meas['ddec'] = shifted.dec.deg - meas['dec']
    master = SkyCoord(obj['cenra0'], obj['cendec0'], unit='deg')

    def east_of_master(prior):
        o, m = obj.copy(), meas.copy()
        forced.update_object(o, m, [np.arange(len(m))], epoch, fitpm=True,
                             position_prior_mas=prior)
        east, _ = master.spherical_offsets_to(SkyCoord(o['cenra'], o['cendec'], unit='deg'))
        return east.mas[0]

    free, loose, tight = east_of_master(None), east_of_master(1e4), east_of_master(0.1)
    assert free > 40
    assert loose == pytest.approx(free, abs=0.1)
    assert abs(tight) < 5


def test_forced_source_steps_prior_low_snr_and_log(tmp_path):
    from astropy.coordinates import SkyCoord
    files, master, epoch, *_ = make_mock_exposures(tmp_path)
    options = dict(mastertab=master, refepoch=epoch, verbose=False, maxiter=20)
    for bad in (dict(step_control='pixel'), dict(step_limit_mas=0),
                dict(position_prior_mas=-1), dict(min_astrometric_snr=np.nan)):
        with pytest.raises(ValueError):
            forced.forced(files, **bad, **options)
    visit, _ = forced.forced(files, **options)
    assert visit.meta['step_control'] == 'visit'
    log = visit.meta['sweep_log']
    assert log and {'fail_position_only', 'fail_flux_only', 'fail_both',
                    'steps_rejected'} <= set(log[0])
    assert log[-1]['converged'] == log[-1]['active'] or log[-1]['sweep'] == 20
    assert np.all(visit['conv_fail'] == 0) and np.all(visit['astrom_snr'] > 10)

    source, _ = forced.forced(files, step_control='source', **options)
    assert source.meta['step_limit_mas'] == pytest.approx(125.0)   # 0.5 x 0.25"
    assert np.all(source['converged'])
    a = SkyCoord(visit['cenra'], visit['cendec'], unit='deg')
    b = SkyCoord(source['cenra'], source['cendec'], unit='deg')
    sigma = np.hypot(visit['cenraerr'], visit['cendecerr'])
    assert np.all(a.separation(b).mas < 0.5 * sigma)
    np.testing.assert_allclose(source['cenpmra'], visit['cenpmra'],
                               atol=float(np.max(visit['cenpmraerr'])))

    held, held_meas = forced.forced(files, min_astrometric_snr=1e6, **options)
    assert np.all(held['astrom_flag'] == forced.ASTROM_LOW_SNR)
    assert not np.any(held['pm_fitted']) and np.all(np.isnan(held['cenpmraerr']))
    np.testing.assert_array_equal(held['cenra'], held['cenra0'])
    np.testing.assert_array_equal(held['cenpmra'], 0.0)
    assert np.all(held['converged']) and np.all(held_meas['amp'] > 0)

    prior, _ = forced.forced(files, position_prior_mas=1e5, **options)
    c = SkyCoord(prior['cenra'], prior['cendec'], unit='deg')
    assert np.all(a.separation(c).mas < 0.1 * sigma)
