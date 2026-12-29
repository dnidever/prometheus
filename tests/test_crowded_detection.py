import numpy as np
import pytest

from prometheus import detection, models, utils
from prometheus.ccddata import CCDData


def _field(positions, fluxes, shape=(120, 120), sigma=1.4, noise=1.0, seed=3):
    y, x = np.mgrid[:shape[0], :shape[1]]
    data = np.zeros(shape)
    for (xc, yc), f in zip(positions, fluxes):
        data += f / (2 * np.pi * sigma**2) * np.exp(-((x - xc)**2 + (y - yc)**2) / (2 * sigma**2))
    data += np.random.default_rng(seed).normal(0, noise, shape)
    return CCDData(data, error=np.full(shape, noise), sky=np.zeros(shape))


def _recovered(found, truth, radius=0.7):
    d = np.hypot(np.asarray(found['x'])[:, None] - truth[:, 0], np.asarray(found['y'])[:, None] - truth[:, 1])
    return np.mean(d.min(axis=0) < radius) if len(found) else 0.0


def test_peaks_separates_crowded_stars_that_native_merges():
    rng = np.random.default_rng(1)
    truth = []
    while len(truth) < 110:
        p = rng.uniform(8, 112, 2)
        if all(np.hypot(*(p - q)) > 5.0 for q in truth):
            truth.append(p)
    truth = np.array(truth)
    image = _field(truth, rng.uniform(150, 600, len(truth)))
    peaks = detection.peakdetect(image, nsigma=5, fwhm=3.3, background=image.sky)
    assert _recovered(peaks, truth) > 0.9
    assert len(peaks) < 1.1 * len(truth)
    if detection.detect_sources is not None:
        native = detection.nativedetect(image, nsigma=1.5, fwhm=3.0, background=image.sky)
        assert _recovered(native, truth) < _recovered(peaks, truth) - 0.3


def test_peaks_subpixel_position_and_flux():
    image = _field([(40.3, 51.7)], [2000.0], shape=(90, 90), noise=0.5)
    cat = detection.peakdetect(image, nsigma=5, fwhm=3.3, background=image.sky)
    assert len(cat) == 1
    assert abs(cat['x'][0] - 40.3) < 0.15 and abs(cat['y'][0] - 51.7) < 0.15
    assert cat['snr_detect'][0] > 50
    assert detection.detect(image, method='peaks', nsigma=5, fwhm=3.3).colnames == cat.colnames


def test_peaks_noise_only_false_detections_are_rare():
    image = _field([], [], shape=(200, 200))
    cat = detection.peakdetect(image, nsigma=4.5, fwhm=3.3, background=image.sky)
    assert len(cat) <= 3


def test_peaks_ignores_masked_pixels():
    image = _field([(30.0, 30.0)], [3000.0], shape=(60, 60))
    image.mask = np.zeros(image.shape, bool)
    image.mask[25:36, 25:36] = True
    cat = detection.peakdetect(image, nsigma=5, fwhm=3.3, background=image.sky)
    assert not np.any(np.hypot(cat['x'] - 30, cat['y'] - 30) < 2)


def test_line_search_shrinks_steps_that_leave_the_model_domain():
    class Bounded:
        def model(self, xdata, *pars, allpars=False):
            if pars[0] > 1.5:
                raise ValueError('Moffat sigmas must be positive and beta must be greater than 1')
            return pars[0] * xdata
    xdata = np.linspace(0, 1, 50)
    flux = 1.4 * xdata
    start = np.array([1.0])
    alpha, step = models.PSFBase.linesearch(Bounded(), xdata, start, np.array([4.0]), flux,
                                            np.ones_like(flux), start[0] * xdata, None, allpars=True)
    assert np.isfinite(alpha)
    assert start[0] + step[0] <= 1.5
    assert step[0] > 0


def test_residual_detection_error_suppresses_psf_ring():
    """A ring left by PSF mismatch around a bright star is not a 4-sigma peak once
    the model term is counted; an isolated faint star well away still is."""
    from prometheus import prometheus as P
    n = 81
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(xx - 40, yy - 40)
    model = 5000 * np.exp(-0.5 * (r / 1.5)**2)
    ring = 0.04 * 5000 * np.exp(-0.5 * ((r - 3.5) / 0.8)**2)   # 4% mismatch at about 2 FWHM
    faint = 60 * np.exp(-0.5 * (np.hypot(xx - 12, yy - 66) / 1.5)**2)
    error = np.full((n, n), 5.0)
    residual = ring + faint
    plain = detection.peakdetect(CCDData(residual, error=error), nsigma=4, fwhm=3.5, background=np.zeros((n, n)))
    error2 = P._residual_detection_error(error, model, 0.05)
    assert error2.shape == error.shape and np.all(error2 >= error)
    assert np.isclose(error2[40, 40], np.hypot(5.0, 250.0))
    fixed = detection.peakdetect(CCDData(residual, error=error2), nsigma=4, fwhm=3.5, background=np.zeros((n, n)))
    dist = lambda cat: np.hypot(np.asarray(cat['x']) - 40, np.asarray(cat['y']) - 40)
    near = lambda cat: int(np.sum((dist(cat) > 1.5) & (dist(cat) < 8)))
    far = lambda cat: int(np.sum(np.hypot(np.asarray(cat['x']) - 12, np.asarray(cat['y']) - 66) < 1.5))
    assert near(plain) > 0 and near(fixed) == 0
    assert far(plain) == 1 and far(fixed) == 1
