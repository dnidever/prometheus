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


def test_joint_master_recovers_source_absent_from_single_visit_catalogs(tmp_path):
    files, _, epoch, _, truth, *_ = make_mock_exposures(tmp_path)
    faint = truth[0].spherical_offsets_by(5.7 * u.arcsec, 1.2 * u.arcsec)
    for file in files:
        companion = file.with_name(file.stem + '_prometheus.fits')
        psf = models.read(str(companion), 4)
        with fits.open(file, mode='update', memmap=False) as image:
            x, y = WCS(image[0].header).world_to_pixel(faint)
            stars = Table({'x': [float(x)], 'y': [float(y)], 'amp': [17.], 'sky': [0.]})
            psf.add(image[0].data, stars, nocopy=True)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    master = forced.joint_master(files, verbose=False, scratch_dir=scratch)
    positions = SkyCoord(master['ra'], master['dec'], unit='deg')
    match = np.argmin(positions.separation(faint))
    assert positions[match].separation(faint).arcsec < .15
    assert master['joint_snr'][match] >= 5
    assert master['nmeas'][match] == len(files)
    assert not any(scratch.iterdir())

    objects, _ = forced.forced(files, refepoch=epoch, maxiter=2, verbose=False,
                               master_method='joint', scratch_dir=scratch)
    assert len(objects) == len(master)
    np.testing.assert_allclose(objects['joint_snr'], master['joint_snr'], equal_nan=True)
