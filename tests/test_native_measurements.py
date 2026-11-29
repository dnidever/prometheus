import numpy as np
import pytest
from astropy.table import Table

from prometheus import aperture, morphology
from prometheus.ccddata import CCDData


pytestmark = pytest.mark.skipif(
    morphology.measure_morphology is None or aperture.measure_apertures is None,
    reason="C++ morphology and aperture photometry are unavailable",
)


def test_morphology_recovers_rotated_gaussian_and_corrects_psf_moments():
    y, x = np.mgrid[:45, :48]
    xc, yc, theta = 21.2, 20.4, 0.48
    a, b = 2.8, 1.6
    u = (x-xc)*np.cos(theta) + (y-yc)*np.sin(theta)
    v = (y-yc)*np.cos(theta) - (x-xc)*np.sin(theta)
    data = 11 + 120*np.exp(-0.5*((u/a)**2 + (v/b)**2))
    image = CCDData(data, sky=np.full_like(data, 11.))
    sources = Table({"x": [xc], "y": [yc], "id": [1]})

    result = morphology.measure(image, sources, radius=12)
    np.testing.assert_allclose([result["morph_x"][0], result["morph_y"][0]], [xc, yc], atol=0.002)
    np.testing.assert_allclose([result["morph_a"][0], result["morph_b"][0]], [a, b], atol=0.003)
    assert result["morph_theta"][0] == pytest.approx(theta, abs=0.002)
    assert result["morph_ellipticity"][0] == pytest.approx(1-b/a, abs=0.002)
    assert 2 < result["morph_rhalf"][0] < 3
    assert result["morph_flags"][0] == 0
    assert "morph_a" not in sources.colnames

    corrected = morphology.measure(image, sources, radius=12, psf_fwhm=np.sqrt(8*np.log(2)))
    assert corrected["morph_a"][0] == pytest.approx(np.sqrt(a*a-1), abs=0.003)
    unresolved = morphology.measure(image, sources, radius=12, psf_fwhm=5)
    assert unresolved["morph_flags"][0] & morphology.UNRESOLVED
    assert np.isnan(unresolved["morph_b"][0])


def test_morphology_flags_masks_edges_and_neighbor_labels():
    data = np.zeros((12, 15))
    data[0:3, 0:3] = 5
    data[2, 3] = 500
    mask = np.zeros_like(data, dtype=bool)
    mask[0, 0] = True
    labels = np.zeros_like(data, dtype=int)
    labels[2, 3] = 2
    image = CCDData(data, mask=mask, sky=np.zeros_like(data))
    sources = Table({"x": [1.], "y": [1.], "id": [1]})
    result = morphology.measure(image, sources, radius=4, segmentation=labels)

    assert result["morph_flux"][0] == 40
    assert result["morph_flags"][0] == morphology.MASKED | morphology.EDGE | morphology.NEIGHBOR


def test_aperture_matches_direct_fractional_pixel_flux_and_variance():
    y, x = np.mgrid[:18, :22]
    data = 12. + 0.2*x + 0.3*y
    error = 1. + 0.1*y
    mask = (x == 6) & (y == 7)
    background = np.full(data.shape, 12.)
    image = CCDData(data, error=error, mask=mask, sky=background)
    xc, yc, radius, subpixels = 6.4, 7.2, 3.2, 8
    catalog = Table({"x": [xc, 0., 90.], "y": [yc, 0., 90.]})
    result = aperture.native_aperphot(image, catalog, aper=radius, subpixels=subpixels)

    fraction = np.zeros_like(data)
    for dx in (np.arange(subpixels)+0.5)/subpixels-0.5:
        for dy in (np.arange(subpixels)+0.5)/subpixels-0.5:
            fraction += (x+dx-xc)**2 + (y+dy-yc)**2 <= radius**2
    fraction /= subpixels**2
    fraction[mask] = 0
    assert result["flux_aper1"][0] == pytest.approx(np.sum(fraction*(data-background)))
    assert result["fluxerr_aper1"][0] == pytest.approx(np.sqrt(np.sum((fraction*error)**2)))
    assert result["area_aper1"][0] == pytest.approx(fraction.sum())
    assert result["flag_aper1"][0] == 2
    assert result["flag_aper1"][1] == 1
    assert result["flag_aper1"][2] & 4
    assert np.isnan(result["flux_aper1"][2])


def test_native_kron_aperture_recovers_gaussian_flux():
    y, x = np.mgrid[:65, :65]
    a, b, amplitude = 2.7, 1.9, 15
    source = amplitude*np.exp(-0.5*(((x-32.3)/a)**2 + ((y-32.2)/b)**2))
    image = CCDData(source, sky=np.zeros_like(source), error=np.ones_like(source))
    catalog = Table({"x": [32.3], "y": [32.2], "a": [a], "b": [b], "theta": [0.]})
    result = aperture.aperphot(image, catalog, method="native")
    assert result["kronrad"][0] == pytest.approx(np.sqrt(np.pi/2), abs=0.02)
    assert result["flux_auto"][0] == pytest.approx(source.sum(), rel=0.015)
    assert result["flag_auto"][0] == 0
