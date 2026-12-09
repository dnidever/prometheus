import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from prometheus import CCDData, coadd
from prometheus.detection import detect


def make_wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [359.999, 30.]
    wcs.wcs.crpix = [24.5, 24.5]
    wcs.wcs.cdelt = [-.2 / 3600, .2 / 3600]
    return wcs


@pytest.mark.parametrize('resampling', ['bilinear', 'lanczos'])
@pytest.mark.parametrize('method,value,error', [
    ('ivar', 3.6, np.sqrt(.8)),
    ('mean', 6., np.sqrt(1.25)),
    ('sum', 12., np.sqrt(5.)),
])
def test_coadd_combination_and_mask(method, value, error, resampling):
    wcs = make_wcs()
    shape = (48, 48)
    mask = np.zeros(shape, dtype=bool)
    mask[12, 13] = True
    first = CCDData(np.full(shape, 2.), error=np.ones(shape), mask=mask, wcs=wcs)
    second = CCDData(np.full(shape, 10.), error=np.full(shape, 2.), wcs=wcs)
    stacked, coverage = coadd([first, second], method=method, projection='exact',
                              output_wcs=wcs, shape=shape, resampling=resampling,
                              return_coverage=True)
    np.testing.assert_allclose(stacked.data[11, 11], value)
    np.testing.assert_allclose(stacked.error[11, 11], error, atol=1.e-9)
    assert coverage[12, 13] == 1
    np.testing.assert_allclose(stacked.data[12, 13], 10.)
    assert coverage[0, 0] == 2


def test_coadd_fits_dither_and_detection(tmp_path):
    wcs = make_wcs()
    shape = (48, 48)
    y, x = np.indices(shape)
    files = []
    for i, shift in enumerate([0., .4]):
        visit = make_wcs()
        visit.wcs.crpix += [shift, 0.]
        data = 50. * np.exp(-((x - 24 - shift)**2 + (y - 24)**2) / 4)
        path = tmp_path / f'visit{i}.fits'
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, visit.to_header(), name='SCI'),
                      fits.ImageHDU(np.ones(shape), name='ERR')]).writeto(path)
        files.append(path)
    kwargs = dict(output_wcs=wcs, shape=shape, return_coverage=True)
    exact, coverage = coadd(files, projection='exact', **kwargs)
    sampled, sampled_coverage = coadd(files, projection='spline', **kwargs)
    np.testing.assert_allclose(sampled.data, exact.data, atol=1.e-6)
    np.testing.assert_allclose(sampled.error, exact.error, rtol=1.e-7)
    np.testing.assert_array_equal(sampled_coverage, coverage)
    assert coverage[24, 24] == 2
    found = detect(sampled, nsigma=5)
    assert np.any(np.hypot(found['x'] - 24, found['y'] - 24) < 1.)
    auto = coadd(files, center=(0., 30.), pixel_scale=.2, rotation=10.)
    assert auto.wcs.wcs.ctype[0] == 'RA---TAN'
    assert np.any(~auto.mask)



def test_coadd_lanczos_fractional_pixel_preserves_constant_and_propagates_error():
    wcs = make_wcs()
    visit = make_wcs()
    visit.wcs.crpix += [.4, 0.]
    shape = (48, 48)
    mask = np.zeros(shape, dtype=bool)
    mask[20, 22] = True
    image = CCDData(np.full(shape, 7.), error=np.full(shape, 2.), mask=mask, wcs=visit)
    stack, coverage = coadd([image], output_wcs=wcs, shape=shape, resampling='lanczos',
                            projection='spline', return_coverage=True)
    taps = .4 - np.arange(-2, 4)
    kernel = np.sinc(taps) * np.sinc(taps / 3)
    np.testing.assert_allclose(stack.data[21, 24], 7.)
    np.testing.assert_allclose(stack.error[21, 24], 2. * np.linalg.norm(kernel) / kernel.sum(),
                               rtol=1.e-8)
    assert coverage[20, 24] == 1
    np.testing.assert_allclose(stack.data[20, 24], 7.)
    assert not stack.mask[20, 24]


def test_native_lanczos_agrees_with_numpy():
    from importlib import import_module

    module = import_module('prometheus.coadd')
    if module._native_lanczos3 is None:
        pytest.skip('Compiled Lanczos resampling is unavailable')
    rng = np.random.default_rng(81)
    data = rng.normal(size=(19, 23))
    variance = rng.uniform(.3, 2., size=data.shape)
    valid = rng.uniform(size=data.shape) > .15
    x = rng.uniform(-1., 23., (16, 18))
    y = rng.uniform(-1., 19., x.shape)
    x[0, :4] = [0, 22, np.nan, 4.]
    y[0, :4] = [0, 18, 1., np.inf]
    expected = module._lanczos3(data, variance, valid, x, y)
    actual = module._native_lanczos3(data, variance, valid, x, y)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1], rtol=1.e-7, atol=3.e-8)
    np.testing.assert_allclose(actual[2], expected[2], rtol=1.e-7, atol=3.e-8)


def _visit(data, error=1., mask=None, wcs=None):
    data = np.asarray(data, dtype=float)
    return CCDData(data, error=np.full(data.shape, error), mask=mask,
                   wcs=make_wcs() if wcs is None else wcs)


def test_coadd_sky_box_size_and_callable_sky():
    shape = (48, 48)
    y, x = np.indices(shape)
    sky = 100. + .5 * x
    first, second = _visit(sky + 3.), _visit(sky + 3.)
    kwargs = dict(output_wcs=make_wcs(), shape=shape, projection='exact')
    meshed = coadd([first, second], subtract_sky=True, sky_box_size=8, **kwargs)
    np.testing.assert_allclose(meshed.data[8:-8, 8:-8], 0., atol=.3)
    exact = coadd([first, second], subtract_sky=lambda image: image.data - 3., **kwargs)
    np.testing.assert_allclose(exact.data, 3.)
    untouched = coadd([first, second], **kwargs)
    np.testing.assert_allclose(untouched.data, sky + 3.)
    with pytest.raises(ValueError):
        coadd([first], sky_box_size=0, subtract_sky=True, **kwargs)
    with pytest.raises(ValueError):
        coadd([first], subtract_sky=lambda image: np.zeros((3, 3)), **kwargs)


@pytest.mark.parametrize('resampling', ['bilinear', 'lanczos'])
@pytest.mark.parametrize('nvisit', [2, 3, 6])
def test_coadd_rejects_single_visit_artefacts(resampling, nvisit):
    rng = np.random.default_rng(nvisit)
    shape = (48, 48)
    visits = [_visit(5. + rng.normal(0., 1., shape)) for _ in range(nvisit)]
    visits[-1].data[20, 30] += 500.                  # cosmic ray
    visits[0].data[10, :] += 40.                     # satellite trail
    kwargs = dict(output_wcs=make_wcs(), shape=shape, projection='exact',
                  resampling=resampling, return_coverage=True)
    plain, _ = coadd(visits, **kwargs)
    clean, coverage, rejected = coadd(visits, reject_outliers=True, return_rejected=True,
                                      **kwargs)
    assert plain.data[20, 30] > 5. + 400. / nvisit
    assert abs(clean.data[20, 30] - 5.) < 4.
    assert rejected[20, 30] == 1 and coverage[20, 30] == nvisit - 1
    assert np.all(np.abs(clean.data[10, 5:-5] - 5.) < 4.)
    assert np.all(rejected[10, 5:-5] == 1)
    # Away from the artefacts and their grown borders nothing is lost.
    quiet = np.ones(shape, dtype=bool)
    quiet[8:13] = False
    quiet[17:24, 26:35] = False
    assert rejected[quiet].sum() <= .002 * quiet.sum() * nvisit
    assert np.all(coverage[quiet] + rejected[quiet] == nvisit)
    # Rejection never removes every contribution, even with two visits.
    assert coverage.min() >= 1
    assert clean.data.max() < 5. + 60. / nvisit


def test_coadd_outlier_fraction_keeps_sharp_star_cores():
    shape = (48, 48)
    y, x = np.indices(shape)
    r2 = (x - 24.)**2 + (y - 24.)**2
    flux = 5000.
    def star(sigma):
        return _visit(flux * np.exp(-r2 / (2 * sigma**2)) / (2 * np.pi * sigma**2))
    # One sharp visit (FWHM 0.8") among broad ones (FWHM 1.3"), 0.2" pixels.
    visits = [star(.8 / .2 / 2.355)] + [star(1.3 / .2 / 2.355) for _ in range(3)]
    kwargs = dict(output_wcs=make_wcs(), shape=shape, projection='exact',
                  reject_outliers=True, return_rejected=True)
    kept, rejected = coadd(visits, **kwargs)
    assert rejected.sum() == 0
    np.testing.assert_allclose(kept.data.sum(), flux, rtol=1.e-3)
    _, strict = coadd(visits, outlier_fraction=0., **kwargs)
    assert strict[24, 24] == 1


def test_coadd_outlier_options_validation():
    visit = _visit(np.ones((48, 48)))
    kwargs = dict(output_wcs=make_wcs(), shape=(48, 48), reject_outliers=True)
    for bad in (dict(outlier_sides='up'), dict(outlier_nsigma=0.),
                dict(outlier_fraction=-1.), dict(outlier_grow=-1)):
        with pytest.raises(ValueError):
            coadd([visit, visit], **kwargs, **bad)
    single, coverage, rejected = coadd([visit], return_coverage=True, return_rejected=True,
                                       **kwargs)
    assert rejected.sum() == 0 and coverage.max() == 1


def test_coadd_outlier_sides():
    rng = np.random.default_rng(3)
    visits = [_visit(5. + rng.normal(0., 1., (48, 48))) for _ in range(5)]
    visits[2].data[30, 15] -= 300.                   # unmasked dead pixel
    kwargs = dict(output_wcs=make_wcs(), shape=(48, 48), projection='exact',
                  reject_outliers=True, return_rejected=True)
    _, positive = coadd(visits, **kwargs)
    both, rejected = coadd(visits, outlier_sides='both', **kwargs)
    assert positive[30, 15] == 0 and rejected[30, 15] == 1
    assert abs(both.data[30, 15] - 5.) < 4.
