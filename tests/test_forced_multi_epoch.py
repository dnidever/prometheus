import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS

from prometheus import forced, groupfit_cpp, models


def make_mock_exposures(tmp_path, tabulated_psfs=False):
    rng = np.random.default_rng(411)
    refepoch = Time('2022-01-01')
    years = np.array([-2., -1., 0., 1., 2.])
    # The close pair tests coupling through the residual image.
    center = SkyCoord(359.99994, 32., unit='deg')
    truth = center.spherical_offsets_by(
        np.array([-2.48, -1.33, 0., 2.1, -0.8]) * u.arcsec,
        np.array([-2.4, -2.28, 0.7, 2.3, 2.]) * u.arcsec,
    )
    pm = np.array([[35., -24.], [-21., 19.], [0., 0.], [49., 31.], [-31., -41.]])
    amplitudes = np.array([4100., 3200., 2600., 2900., 3800.])
    yy, xx = np.indices((84, 90))
    files = []
    expected_pixels = []
    for i, year in enumerate(years):
        angle = np.deg2rad([-18, 7, 0, 23, -9][i])
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        wcs.wcs.crval = [center.ra.deg, center.dec.deg]
        wcs.wcs.crpix = [42 + [0, 4, -5, 2, -2][i], 40 + [0, -3, 1, 5, -4][i]]
        wcs.wcs.cd = 0.25 / 3600 * np.array(
            [[-np.cos(angle), np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        date = refepoch + year * u.yr
        header = wcs.to_header()
        header['DATE-OBS'] = date.isot
        header['EXPTIME'] = 60
        header['FILTER'] = 'mock r'
        psf = models.PSFGaussian([1.25 + 0.04*i, 1.36, angle], npix=17)
        if tabulated_psfs:
            stamp_y, stamp_x = np.mgrid[-8:9, -8:9]
            correction = 0.06 * stamp_x * np.exp(-(stamp_x**2 + stamp_y**2) / 4)
            if tabulated_psfs == 'fine':
                fy, fx = np.mgrid[-6:7, -6:7] * .5
                fine = .05 * (fy + fx) * np.exp(-(fx**2 + fy**2) / 4)
                psf.lookup = models.CoreLookup(correction, fine, 1.5, 3.)
            elif i % 2 == 0:
                stamp = psf(stamp_x, stamp_y, [1., 0., 0.]) + correction
                psf = models.PSFEmpirical(stamp)
            else:
                spatial = np.stack((correction, correction / 5, correction / 8,
                                    -correction / 6), axis=-1)
                psf.lookup = models.PSFEmpirical(spatial, imshape=yy.shape, lookup=True)
        position = truth.spherical_offsets_by(pm[:, 0]*year*u.mas, pm[:, 1]*year*u.mas)
        x, y = wcs.world_to_pixel(position)
        expected_pixels.append(np.column_stack((x, y)))
        signal = 90. + 0.035*xx + 0.03*yy
        scale = 0.8 + 0.1*i
        cat = Table({'amp': amplitudes * scale, 'x': x, 'y': y, 'sky': np.zeros(len(x))})
        psf.add(signal, cat, nocopy=True)
        image = rng.poisson(signal) + rng.normal(0., 3., signal.shape)
        path = tmp_path / f'epoch{i}.fits'
        fits.HDUList([fits.PrimaryHDU(image, header),
                      fits.ImageHDU(np.sqrt(signal + 9))]).writeto(path)
        files.append(path)
        detections = Table({'ra': position.ra.deg, 'dec': position.dec.deg,
                            'psfamp': cat['amp'], 'psfflux': cat['amp'] * psf.flux()})
        psf_hdus = psf.tohdu()
        if not isinstance(psf_hdus, fits.HDUList):
            psf_hdus = [psf_hdus]
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(detections),
                      fits.ImageHDU(), fits.ImageHDU(), *psf_hdus]).writeto(tmp_path / f'epoch{i}_prometheus.fits')

    initial = truth.spherical_offsets_by(
        np.array([48., -38., 66., -51., 42.]) * u.mas,
        np.array([27., 55., -52., 32., -57.]) * u.mas,
    )
    master = Table({'ra': initial.ra.deg, 'dec': initial.dec.deg})
    expected_amp = np.concatenate([amplitudes * (0.8 + 0.1*i) for i in range(5)])
    return files, master, refepoch, years, truth, pm, np.vstack(expected_pixels), expected_amp


@pytest.mark.parametrize("tabulated_psfs", [False, True, "fine"])
def test_forced_recovers_motion_in_dithered_exposures(tmp_path, monkeypatch, tabulated_psfs):
    if tabulated_psfs == 'fine' and not groupfit_cpp.fine_core_lookup:
        pytest.skip("C++ fine-core lookup is unavailable")
    if tabulated_psfs:
        if not forced.forced_bilinear_lookup:
            pytest.skip("C++ forced lookup fitting is unavailable")

        def unexpected_fallback(*args, **kwargs):
            pytest.fail("This exposure should fit and relocate the sources in C++")

        monkeypatch.setattr(forced, "solve", unexpected_fallback)

    (files, master, refepoch, years, truth, pm,
     expected_pixels, expected_amp) = make_mock_exposures(tmp_path, tabulated_psfs)
    sources, meas = forced.forced(files, mastertab=master, refepoch=refepoch, verbose=False)
    fixed, fixed_meas = forced.forced(files, mastertab=master, fitpm=False,
                                     refepoch=refepoch, verbose=False)
    recovered = SkyCoord(sources['cenra'], sources['cendec'], unit='deg')
    recovered_pm = np.column_stack((sources['cenpmra'], sources['cenpmdec']))
    residual_pixels = np.column_stack((meas['x'], meas['y'])) - expected_pixels
    fixed_residual = np.column_stack((fixed_meas['x'], fixed_meas['y'])) - expected_pixels
    assert np.all(sources['pm_fitted'])
    assert np.all(sources['converged'])
    assert not np.any(fixed['pm_fitted'])
    np.testing.assert_allclose(recovered.separation(truth).mas, 0, atol=12)
    np.testing.assert_allclose(recovered_pm, pm, atol=10)
    np.testing.assert_allclose(meas['amp'], expected_amp, rtol=0.045)
    assert np.linalg.norm(residual_pixels) < 0.3 * np.linalg.norm(fixed_residual)
    assert np.mean(meas['chisq']) < np.mean(fixed_meas['chisq'])
    for i, file in enumerate(files):
        rows = meas[meas['imindex'] == i]
        wcs = WCS(fits.getheader(file))
        ra, dec, x, y = forced.compute_image_coordinates(
            sources, wcs, refepoch + years[i] * u.yr, refepoch)
        np.testing.assert_allclose(rows['x'], x, atol=1e-8)
        np.testing.assert_allclose(rows['y'], y, atol=1e-8)
        psf = models.read(str(file.with_name(file.stem + '_prometheus.fits')), 4)
        normalization = psf.flux_scale(rows['x'], rows['y'])
        np.testing.assert_allclose(rows['flux'], rows['amp'] * normalization)
        np.testing.assert_allclose(rows['fluxerr'], rows['amp_error'] * normalization)

    automatic, auto_meas = forced.forced(files, verbose=False)
    assert np.all(automatic['pm_fitted'])
    auto_pm = np.column_stack((automatic['cenpmra'], automatic['cenpmdec']))
    np.testing.assert_allclose(auto_pm, pm, atol=10)
    assert len(auto_meas) == 25

    short, _ = forced.forced(files[:2], verbose=False)
    assert not np.any(short['pm_fitted'])
    np.testing.assert_array_equal(short['cenpmra'], 0)
    np.testing.assert_array_equal(short['cenpmdec'], 0)


def test_forced_residual_storage_budget(tmp_path):
    files, master, refepoch, *_ = make_mock_exposures(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    common = dict(mastertab=master, refepoch=refepoch, verbose=False,
                  scratch_dir=scratch, maxiter=2)
    reference, reference_meas = forced.forced(files, **common)
    assert reference.meta["residual_ram_exposures"] == 5
    assert reference.meta["residual_disk_exposures"] == 0
    exposure_bytes = reference.meta["residual_ram_bytes"] // len(files)
    for cached in (0, 2):
        budget = cached * exposure_bytes / 1024**2
        sources, meas = forced.forced(files, ram_budget_mib=budget, **common)
        assert sources.meta["residual_ram_exposures"] == cached
        assert sources.meta["residual_disk_exposures"] == len(files) - cached
        assert sources.meta["residual_ram_bytes"] == cached * exposure_bytes
        assert sources.meta["residual_disk_bytes"] == (len(files) - cached) * exposure_bytes
        assert not any(scratch.iterdir())
        for column in ("cenra", "cendec", "cenpmra", "cenpmdec"):
            np.testing.assert_array_equal(sources[column], reference[column])
        for column in ("x", "y", "flux", "fluxerr"):
            np.testing.assert_array_equal(meas[column], reference_meas[column])


@pytest.mark.parametrize("mode", ["affine", "polynomial"])
def test_forced_wcs_approximation(mode, tmp_path):
    from prometheus._forced_wcs import project_forced_coordinates

    if project_forced_coordinates is None:
        pytest.skip("Native WCS evaluation is unavailable")
    files, master, refepoch, *_ = make_mock_exposures(tmp_path)
    common = dict(mastertab=master, refepoch=refepoch, maxiter=8, verbose=False)
    exact, exact_meas = forced.forced(files, **common)
    result, meas = forced.forced(files, projection_mode=mode, **common)
    assert result.meta["projection_exposures"] == len(files)
    expected = SkyCoord(exact['cenra'], exact['cendec'], unit='deg')
    fitted = SkyCoord(result['cenra'], result['cendec'], unit='deg')
    assert np.max(expected.separation(fitted).mas) < 0.1
    for column in ("cenpmra", "cenpmdec"):
        np.testing.assert_allclose(result[column], exact[column], atol=0.1)
    np.testing.assert_allclose(meas["flux"], exact_meas["flux"], rtol=0.001)
    for i, file in enumerate(files):
        rows = meas[meas['imindex'] == i]
        sky = SkyCoord(rows["ra"], rows["dec"], unit="deg")
        x, y = WCS(fits.getheader(file)).world_to_pixel(sky)
        np.testing.assert_allclose(rows["x"], x, atol=1e-8)
        np.testing.assert_allclose(rows["y"], y, atol=1e-8)


def test_centroid_weighting_uses_visit_precision_for_proper_motion():
    epoch = Time('2022-01-01')
    years = np.array([-2., -1., 0., 1., 2.])
    motion = np.array([12., -9.])
    center = SkyCoord(359.9999, 32., unit='deg')
    offsets = years[:, None] * motion + [30., -20.]
    offsets[-1] += [100., -60.]
    visits = center.spherical_offsets_by(offsets[:, 0] * u.mas, offsets[:, 1] * u.mas)
    measurements = Table(dict(
        npix=np.full(5, 15), amp=np.full(5, 100.), amp_error=np.ones(5),
        ra=visits.ra.deg, dec=visits.dec.deg, dra=np.zeros(5), ddec=np.zeros(5),
        objindex=np.zeros(5, dtype=int), jd=epoch.jd + 365.25 * years,
        chisq=np.ones(5), cov_east_east=[1, 1, 1, 1, 10000],
        cov_east_north=[.5, .5, .5, .5, 5000], cov_north_north=[2, 2, 2, 2, 20000],
    ))
    objects = Table(dict(cenra=[center.ra.deg], cendec=[center.dec.deg],
                         cenpmra=[0.], cenpmdec=[0.], pm_fitted=[False], chisq=[0.]))
    for weighting in ('centroid', 'snr'):
        trial = objects.copy()
        forced.update_object(trial, measurements, [np.arange(5)], epoch,
                             fitpm=True, weighting=weighting)
        recovered = np.array([trial['cenpmra'][0], trial['cenpmdec'][0]])
        assert trial['pm_fitted'][0]
        if weighting == 'centroid':
            np.testing.assert_allclose(recovered, motion, atol=0.02)
        else:
            np.testing.assert_allclose(recovered, motion + [20., -12.], atol=0.02)


@pytest.mark.parametrize("options, amplitude, tolerance",
                         [({"measure_shapes": True}, 30., .25),
                          ({"refine": True, "measure_shapes": True}, 17., .15)],
                         ids=["default", "refined"])
def test_joint_master_recovers_source_absent_from_single_visit_catalogs(
        tmp_path, options, amplitude, tolerance):
    files, _, epoch, _, truth, *_ = make_mock_exposures(tmp_path)
    faint = truth[0].spherical_offsets_by(5.7 * u.arcsec, 1.2 * u.arcsec)
    for file in files:
        companion = file.with_name(file.stem + '_prometheus.fits')
        psf = models.read(str(companion), 4)
        with fits.open(file, mode='update', memmap=False) as image:
            x, y = WCS(image[0].header).world_to_pixel(faint)
            stars = Table({'x': [float(x)], 'y': [float(y)], 'amp': [amplitude], 'sky': [0.]})
            psf.add(image[0].data, stars, nocopy=True)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    master = forced.joint_master(files, verbose=False, scratch_dir=scratch, **options)
    positions = SkyCoord(master['ra'], master['dec'], unit='deg')
    match = np.argmin(positions.separation(faint))
    assert positions[match].separation(faint).arcsec < tolerance
    assert master['joint_snr'][match] >= 5
    assert master['nmeas'][match] == len(files)
    assert master['joint_fwhm_major'].unit == u.arcsec
    assert master['joint_pa'].unit == u.deg
    assert master['joint_fwhm_major'][match] >= master['joint_fwhm_minor'][match] > 0
    assert np.all(np.isnan(master['joint_fwhm_major'][~np.isfinite(master['joint_snr'])]))
    assert not any(scratch.iterdir())

    objects, _ = forced.forced(files, refepoch=epoch, maxiter=2, verbose=False,
                               master_method='joint', scratch_dir=scratch, master_options=options)
    assert len(objects) == len(master)
    np.testing.assert_allclose(objects['joint_snr'], master['joint_snr'], equal_nan=True)


@pytest.mark.parametrize('psf_mode', ['analytic', 'binned', 'empirical', 'fine'])
def test_joint_native_scores_match_python(tmp_path, monkeypatch, psf_mode):
    from prometheus import _joint_detection as joint

    if joint.joint_pixel_scores is None:
        pytest.skip('C++ joint scoring is unavailable')
    files, *_ = make_mock_exposures(tmp_path)
    info = forced.getimageinfo([str(files[0])], verbose=False)[0]
    psf = info['psf']
    iy, ix = np.mgrid[-8:9, -8:9]
    correction = .08 * (ix + .6) * np.exp(-(ix**2 + iy**2) / 7)
    if psf_mode == 'binned':
        psf.binned = True
    elif psf_mode == 'empirical':
        stamp = psf(ix, iy, [1., 0., 0.]) + correction
        info['psf'] = models.PSFEmpirical(np.maximum(stamp, 0.), korder=1)
    elif psf_mode == 'fine':
        fy, fx = np.mgrid[-6:7, -6:7] * .5
        fine = .05 * (fy + fx + .5) * np.exp(-(fx**2 + fy**2) / 4)
        psf.lookup = models.CoreLookup(correction, fine, 1.5, 3.)
    assert groupfit_cpp.native_psf(info['psf'], allow_bilinear=True) is not None
    info['joint_flux_scale'] = 1.3
    wcs = info['wcs']
    coordinates = wcs.pixel_to_world([.21, 12.18, 45.73, 88.4, -2.],
                                    [2.4, 70.93, 43.81, 82.5, 44.])
    signal, weight = joint._visit_image(info, None, .1)
    weight[::3, ::2] = 0.
    monkeypatch.setattr(joint, '_visit_image', lambda *_: (signal, weight))
    native = joint._native_score([info], coordinates, None, .1)
    monkeypatch.setattr(joint, 'joint_pixel_scores', None)
    reference = joint._native_score([info], coordinates, None, .1)
    np.testing.assert_allclose(native, reference, rtol=1e-11, atol=1e-12)


def test_joint_tile_accumulation_matches_scipy():
    from scipy.ndimage import map_coordinates

    from prometheus import _joint_detection as joint

    if joint.accumulate_joint_tile is None:
        pytest.skip('C++ joint map accumulation is unavailable')
    rng = np.random.default_rng(437)
    numerator = rng.normal(size=(8, 10))
    information = rng.uniform(size=(8, 10))
    information[:2, :2] = 0.
    x = np.array([[0., .3, 4.7, 9., np.nan], [-1., 2., 7.3, 9.01, 8.]])
    y = np.array([[0., .8, 1.2, 7., 1.], [1., np.inf, 6.1, 1., 7.01]])
    valid = (x >= 0) & (x <= 9) & (y >= 0) & (y <= 7)
    index = np.s_[1:3, 2:7]
    actual = [np.ones((4, 9)), np.ones((4, 9)), np.ones((4, 9), dtype=np.uint32)]
    expected = [plane.copy() for plane in actual]
    sampled = map_coordinates(information, [y[valid], x[valid]], order=1, prefilter=False)
    expected[0][index][valid] += map_coordinates(
        numerator, [y[valid], x[valid]], order=1, prefilter=False)
    expected[1][index][valid] += sampled
    expected[2][index][valid] += sampled > 0
    joint.accumulate_joint_tile(numerator, information, x, y, *(p[index] for p in actual))
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)


def test_joint_sampled_projection_matches_distorted_wcs():
    from astropy.wcs import Sip

    from prometheus import _joint_detection as joint

    grid = WCS(naxis=2)
    grid.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    grid.wcs.crval = [359.99, 32.]
    grid.wcs.crpix = [80., 90.]
    grid.wcs.cdelt = [-.06 / 3600, .06 / 3600]
    detector = grid.deepcopy()
    detector.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    a = np.zeros((4, 4))
    b = np.zeros_like(a)
    a[2, 0], b[0, 2] = 2.e-5, -2.e-5
    a[1, 2] = 4.e-8
    detector.sip = Sip(a, b, None, None, detector.wcs.crpix)
    bounds = np.array([[0, 0], [160, 180]])
    projection = joint._sampled_projection(detector, grid, bounds)
    assert projection is not None
    xs, ys = np.arange(2, 159, 5), np.arange(3, 179, 5)
    x, y = np.meshgrid(xs, ys, indexing='ij')
    px, py = detector.world_to_pixel(grid.pixel_to_world(x, y))
    error = np.hypot(px - projection[0](xs, ys), py - projection[1](xs, ys))
    assert np.max(error) < .001



def test_joint_peak_shapes_recover_elliptical_gaussian():
    from prometheus import _joint_detection as joint

    y, x = np.mgrid[-4:5, -4:5]
    angle = np.deg2rad(27.)
    major = x * np.sin(angle) + y * np.cos(angle)
    minor = x * np.cos(angle) - y * np.sin(angle)
    image = np.exp(-.5 * ((major / 2.5)**2 + (minor / 1.5)**2))
    planes = (image, np.ones_like(image), np.full_like(image, 2))
    result = joint._peak_shapes(planes, np.array([[4, 4], [0, 0]]), 2)
    np.testing.assert_allclose(result[0], [2.5 * 2.354820045, 1.5 * 2.354820045, 27.])
    assert np.isnan(result[1]).all()


def test_forced_skips_frozen_sources_until_final_flux_pass(tmp_path, monkeypatch):
    files, master, epoch, *_ = make_mock_exposures(tmp_path, False)
    fit_exposure = forced._fit_exposure
    visits = []

    def track_fit(info, store, index, objects, rows, refepoch, *, recenter, **kwargs):
        fit_exposure(info, store, index, objects, rows, refepoch, recenter=recenter, **kwargs)
        if recenter:
            # Keep one source active to exercise partial visits.
            rows['damp'][rows['objindex'] == 0] = np.inf
        if index == 0:
            visits.append((recenter, len(rows)))

    monkeypatch.setattr(forced, '_fit_exposure', track_fit)
    options = dict(mastertab=master, refepoch=epoch, verbose=False, maxiter=12)
    objects, frozen = forced.forced(files, **options)
    assert any(recenter and 0 < count < len(master) for recenter, count in visits)
    assert visits[-1] == (False, len(master))
    assert objects['niter'][0] == options['maxiter']
    assert min(objects['niter'][1:]) < options['maxiter']

    visits.clear()
    _, reference = forced.forced(files, freeze_converged=False, **options)
    assert all(count == len(master) for _, count in visits)
    np.testing.assert_allclose(frozen['flux'], reference['flux'], rtol=0.003)
