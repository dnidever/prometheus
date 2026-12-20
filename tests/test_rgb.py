import numpy as np
import pytest

from prometheus import CCDData, rgb_image
from prometheus.rgb import save_rgb


def test_rgb_equal_bands_are_grey_and_noise_sets_stretch():
    rng = np.random.default_rng(1)
    image = rng.normal(0., 1., (40, 50))
    image[20, 25] = 5000.
    rgb = rgb_image(image, image, image)
    assert rgb.shape == (40, 50, 3) and rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb[..., 0], rgb[..., 1])
    np.testing.assert_array_equal(rgb[..., 1], rgb[..., 2])
    assert rgb[20, 25, 0] == 255
    assert 0 < np.median(rgb[..., 0][image > 0]) < 128


def test_rgb_saturation_keeps_hue_and_scales_balance():
    red = np.full((4, 4), 100.)
    green = np.full((4, 4), 50.)
    blue = np.zeros((4, 4))
    rgb = rgb_image(red, green, blue, stretch=1.)
    np.testing.assert_array_equal(rgb[0, 0], [255, 128, 0])
    balanced = rgb_image(red, green, blue, scales=(.5, 1., 1.), stretch=1.)
    assert balanced[0, 0, 0] == balanced[0, 0, 1] == 255


def test_rgb_masked_pixels_are_black_and_ccddata_accepted():
    data = np.full((6, 6), 10.)
    mask = np.zeros((6, 6), dtype=bool)
    mask[2, 3] = True
    data[4, 4] = np.nan
    band = CCDData(data, error=np.ones((6, 6)), mask=mask)
    rgb = rgb_image(band, band, data, stretch=1., fill_radius=0)
    assert np.all(rgb[2, 3] == 0) and np.all(rgb[4, 4] == 0)
    assert np.all(rgb[0, 0] > 0)


def test_rgb_validation():
    image = np.ones((5, 5))
    with pytest.raises(ValueError):
        rgb_image(image, image, np.ones((4, 5)))
    with pytest.raises(ValueError):
        rgb_image(image, image, image, scales=(1., 0., 1.))
    with pytest.raises(ValueError):
        rgb_image(image, image, image, Q=0.)
    with pytest.raises(ValueError):
        save_rgb(np.zeros((3, 3)), 'x.png')


def test_save_rgb_puts_row_zero_at_bottom(tmp_path):
    image = pytest.importorskip('PIL.Image')
    rgb = np.zeros((3, 2, 3), dtype=np.uint8)
    rgb[0] = 255
    path = tmp_path / 'test.png'
    save_rgb(rgb, path)
    written = np.asarray(image.open(path))
    assert np.all(written[-1] == 255) and np.all(written[0] == 0)


def test_rgb_fills_small_masked_holes_only():
    data = np.full((40, 40), 10.)
    data[5:8, 5:8] = np.nan                      # small hole, e.g. a saturated core
    data[20:, :] = np.nan                        # large uncovered area
    rgb = rgb_image(data, data, data, stretch=1., fill_radius=3)
    assert np.all(rgb[6, 6] == rgb[0, 0]) and np.all(rgb[0, 0] > 0)
    assert np.all(rgb[25:] == 0) and np.all(rgb[20:23] > 0)
    with pytest.raises(ValueError):
        rgb_image(data, data, data, fill_radius=-1)


def test_rgb_fill_keeps_hue_of_cores_saturated_in_some_bands():
    y, x = np.indices((41, 41))
    star = 1000. * np.exp(-((x - 20.)**2 + (y - 20.)**2) / 8.)
    red, green, blue = 2. * star, star.copy(), .5 * star
    core = star > 500.
    red[core] = np.nan                          # saturated in the red band only
    rgb = rgb_image(red, green, blue, stretch=50., Q=3.)
    reference = rgb_image(2. * star, star, .5 * star, stretch=50., Q=3.)
    np.testing.assert_allclose(rgb[20, 20].astype(float), reference[20, 20], atol=2)
