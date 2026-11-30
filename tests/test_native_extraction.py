import numpy as np
import pytest

from prometheus import detection, sky
from prometheus.ccddata import CCDData


pytestmark = pytest.mark.skipif(
    detection.detect_sources is None, reason="C++ source extraction is unavailable",
)


def test_native_sky_recovers_gradient_with_bright_pixels_and_mask():
    y, x = np.mgrid[:114, :157]
    expected = 35 + 0.017 * x - 0.026 * y
    rng = np.random.default_rng(231)
    data = expected + rng.normal(0, 0.5, x.shape)
    data[10:17, 12:20] += 900
    data[23, 7] = np.nan
    mask = (x < 5) & (y < 35)
    data[mask] = 3000
    image = CCDData(data, error=np.ones_like(data), mask=mask)

    actual = sky.nativesky(image, box_size=(48, 40))
    assert actual.shape == expected.shape
    assert np.max(np.abs(actual - expected)) < 0.2


def test_native_detection_reports_shapes_flags_and_segmentation():
    data = np.full((27, 30), 10.)
    data[0:3, 0:3] += 20
    data[11:14, 18:22] += 10
    data[9, 9] += 500
    data[24, 25] += 5  # rejected by minarea
    mask = np.zeros(data.shape, dtype=bool)
    mask[9, 9] = True
    image = CCDData(data, error=np.ones_like(data), mask=mask)
    catalog, labels = detection.detect(
        image, method="native", fwhm=None, segmentation_map=True,
    )
    np.testing.assert_array_equal(catalog["id"], [1, 2])
    np.testing.assert_allclose(catalog["x"], [1, 19.5], atol=1e-12)
    np.testing.assert_allclose(catalog["y"], [1, 12], atol=1e-12)
    np.testing.assert_array_equal(catalog["npix"], [9, 12])
    assert catalog["flags"][0] == 8
    assert catalog["flags"][1] == 0
    assert labels[9, 9] == labels[24, 25] == 0
    assert set(np.unique(labels)) == {0, 1, 2}
    assert np.all(catalog["a"] >= catalog["b"])
    assert {"cxx", "cyy", "cxy", "fwhm"}.issubset(catalog.colnames)


def test_native_empty_catalog_preserves_shape_and_columns():
    data = np.full((12, 18), 10.)
    image = CCDData(data, error=np.ones_like(data))
    catalog, labels = detection.nativedetect(image, segmentation_map=True)
    assert len(catalog) == 0
    assert "flux" in catalog.colnames
    assert labels.shape == data.shape and not labels.any()


def test_native_catalog_feeds_aperture_photometry():
    from prometheus.aperture import aperphot

    y, x = np.mgrid[:45, :50]
    data = 20. + 70. * np.exp(-((x - 20.3)**2 + (y - 22.4)**2) / (2 * 1.4**2))
    image = CCDData(data, error=np.ones_like(data), gain=1, skyfunc=sky.nativesky)
    catalog = detection.detect(image, method="native", nsigma=3)
    output = aperphot(image, catalog)

    assert len(output) == 1
    assert output["flux_auto"][0] > 500
    assert np.isfinite(output["magerr_auto"][0])


def test_native_deblend_splits_touching_stars_and_preserves_pixels():
    y, x = np.mgrid[:44, :55]
    data = (70*np.exp(-((x-23.2)**2 + (y-21.1)**2)/(2*1.35**2)) +
            56*np.exp(-((x-28.5)**2 + (y-21.4)**2)/(2*1.35**2)))
    image = CCDData(data, error=np.ones_like(data), sky=np.zeros_like(data))
    options = dict(nsigma=2, fwhm=None, segmentation_map=True, background=image.sky)
    single, combined = detection.nativedetect(image, **options)
    split, labels = detection.nativedetect(image, deblend=True, **options)
    assert len(single) == 1
    assert len(split) == 2
    assert np.all(np.asarray(split["flags"]) & 1)
    np.testing.assert_allclose(np.sort(split["x"]), [23.2, 28.5], atol=0.7)
    np.testing.assert_array_equal(combined > 0, labels > 0)
    np.testing.assert_allclose(np.sum(split["flux"]), single["flux"][0])
    for object_id, count in zip(split["id"], split["npix"]):
        assert np.count_nonzero(labels == object_id) == count


def test_native_deblend_merges_low_prominence_peak():
    data = np.zeros((15, 21))
    data[6:9, 4:17] = 9
    data[7, 6] = 12
    data[7, 14] = 10
    image = CCDData(data, error=np.ones_like(data), sky=np.zeros_like(data))
    catalog = detection.detect(image, method="native", native_deblend=True,
                               deblend_sigma=2, fwhm=None)
    assert len(catalog) == 1
    assert catalog["flags"][0] == 0


def test_native_backends_are_the_defaults(monkeypatch):
    from astropy.table import Table
    from prometheus import aperture, groupfit, models

    def unexpected_sep():
        pytest.fail("Default photometry must not load SEP")

    for module in (sky, detection, aperture, groupfit):
        monkeypatch.setattr(module, "_require_sep", unexpected_sep)

    y, x = np.mgrid[:40, :40]
    data = 23. + 90 * np.exp(-((x-10.2)**2 + (y-19.3)**2) / 4)
    mask = x > 15
    data[mask] += 1e5
    image = CCDData(data, error=np.ones_like(data), mask=mask, gain=1)
    assert np.median(image.sky) == pytest.approx(23., abs=0.04)
    catalog = detection.detect(image, nsigma=3)
    assert len(catalog) == 1
    phot = aperture.aperphot(image, catalog)
    assert phot["area_aper1"][0] > 20

    psf = models.PSFGaussian([np.sqrt(2), np.sqrt(2), 0.], npix=15)
    stars = Table({"x": [10.2], "y": [19.3], "amp": [90.]})
    fitter = groupfit.GroupFitter(psf, image, stars, fitradius=4)
    assert np.median(fitter.skyim) == pytest.approx(23., abs=0.04)


def test_ccddata_preserves_selected_sky_estimator():
    def constant_sky(image):
        return np.full(image.shape, 40.)

    image = CCDData(np.ones((8, 9)), skyfunc=constant_sky)
    for view in (image, image.copy(), image[1:7, 2:6]):
        np.testing.assert_array_equal(view.sky, np.full(view.shape, 40.))


def test_native_filtered_noise_tracks_noise_across_image():
    rng = np.random.default_rng(81)
    y, x = np.mgrid[:256, :256]
    noise = np.where(x < 128, 0.5, 2.0)
    data = rng.normal(0, noise)
    for xc in [63, 191]:
        data += 40 * np.exp(-((x - xc)**2 + (y - 63)**2) / 4)
    image = CCDData(data, error=np.ones_like(data))
    options = dict(nsigma=5, fwhm=2, background=np.zeros_like(data))
    fixed = detection.nativedetect(image, **options)
    calibrated = detection.nativedetect(image, filtered_noise=True, **options)

    def threshold(catalog, x):
        nearest = np.argmin((catalog["x"] - x)**2 + (catalog["y"] - 63)**2)
        assert abs(catalog["x"][nearest] - x) < 1
        return catalog["thresh"][nearest]

    assert threshold(fixed, 63) == threshold(fixed, 191) == 5
    assert threshold(calibrated, 191) > 3 * threshold(calibrated, 63)


@pytest.mark.parametrize("options, dimensions", [({}, 2), ({"psf_detection": "gaussian"}, 1),
                                                  ({"psf_detection": None, "fitmethod": "group"}, None),
                                                  ({"psf_detection": None, "fitmethod": "qr"}, None)])
def test_pipeline_redetects_original_image_after_estimating_psf(monkeypatch, options, dimensions):
    from prometheus import allfit, getpsf, run, synth

    image = synth.tutorial_star_field()
    events = []
    original_detect, original_getpsf, original_fit = detection.detect, getpsf.getpsf, allfit.fit

    def record_detection(frame, *args, **kwargs):
        np.testing.assert_array_equal(frame.data, image.data)
        kernel = kwargs["kernel"]
        events.append(("detect", kwargs["nsigma"], None if kernel is None else kernel.ndim))
        return original_detect(frame, *args, **kwargs)

    def record_psf(*args, **kwargs):
        events.append(("getpsf",))
        return original_getpsf(*args, **kwargs)

    def record_fit(*args, **kwargs):
        events.append(("fit", kwargs["method"]))
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(detection, "detect", record_detection)
    monkeypatch.setattr(getpsf, "getpsf", record_psf)
    monkeypatch.setattr(allfit, "fit", record_fit)
    catalog, _, _, _ = run(image, ndetsigma=2.7, npsfpix=15, psfrobust=True, **options)

    assert len(catalog) > 180
    if dimensions is None:
        assert events == [("detect", 2.7, None), ("getpsf",), ("fit", "qr")]
    else:
        assert events == [("detect", 3.0, None), ("getpsf",), ("detect", 2.7, dimensions), ("fit", "sequential")]


@pytest.mark.parametrize("name, shape", [("nircam", (768, 768)), ("decam", (4094, 2046))])
def test_load_example_data(name, shape):
    from prometheus import load_example

    image = load_example(name)
    assert image.shape == shape
    assert image.wcs.has_celestial
    assert image.mask.dtype == np.dtype(bool)
    assert np.all(np.isfinite(image.data[~image.mask]))
    assert np.all(np.isfinite(image.error[~image.mask]))
    assert np.all(image.error[~image.mask] > 0)


@pytest.mark.parametrize("sigma,expected", [(0.65, True), (1.35, False)])
def test_automatic_pixel_integration_uses_observed_psf_star_width(sigma, expected):
    from prometheus import models
    from prometheus.prometheus import run

    rng = np.random.default_rng(451)
    y, x = np.indices((176, 176))
    sky_level = 40.
    data = rng.normal(sky_level, 1., x.shape)
    truth = models.PSFGaussian([sigma, sigma, 0.], npix=15, binned=True)
    for iy in range(17, 161, 16):
        for ix in range(17, 161, 16):
            xc, yc = (ix, iy) + rng.uniform(-0.45, 0.45, 2)
            data += truth(x, y, [np.exp(rng.uniform(np.log(45.), np.log(1200.))), xc, yc])

    image = CCDData(data, error=np.ones_like(data), sky=np.full_like(data, sky_level))
    catalog, _, _, psf = run(
        image, psfname='auto', binned='auto', lookup='auto', ndetsigma=3, npsfpix=15,
    )
    assert psf.binned is expected
    assert catalog.meta['PSFBIN'] is expected
    assert catalog.meta['PSFBMOD'] == 'auto'
    assert catalog.meta['PSFBSRC'] == 'gaussian'
    assert (catalog.meta['PSFBFWH'] <= 2.0) == expected
    assert catalog.meta['PSFMOD'] in ('gaussian', 'moffat', 'penny')
    assert catalog.meta['PSFLKMOD'] == 'auto'

    explicit, _, _, psf = run(
        image, binned=not expected, ndetsigma=3, npsfpix=15, psfrobust=True,
    )
    assert psf.binned is (not expected)
    assert 'PSFBIN' not in explicit.meta


def test_ccddata_copy_preserves_sky_without_sharing_storage():
    calls = []

    def estimate(image):
        calls.append(True)
        return np.full(image.shape, 99.0)

    original = CCDData(np.ones((5, 7)), sky=np.full((5, 7), 17.0), skyfunc=estimate)
    copied = original.copy()
    np.testing.assert_array_equal(copied.sky, original.sky)
    copied.sky[0, 0] = 21.0
    assert original.sky[0, 0] == 17.0
    assert not calls

    lazy = CCDData(np.ones((5, 7)), skyfunc=estimate).copy()
    assert not calls
    np.testing.assert_array_equal(lazy.sky, 99.0)
    assert len(calls) == 1
