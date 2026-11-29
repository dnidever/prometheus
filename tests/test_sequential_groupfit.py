import numpy as np
import pytest
from astropy.table import Table

from prometheus import allfit, groupfit, models
from prometheus.ccddata import CCDData


@pytest.mark.parametrize("recenter", [False, True])
def test_sequential_recovers_blended_stars(recenter):
    psf = models.PSFGaussian([1.2, 1.3, 0.1], npix=17)
    y, x = np.mgrid[:36, :36]
    truth = [(110., 15.2, 16.1), (72., 18.1, 16.4), (47., 17.1, 19.3)]
    data = np.full(x.shape, 30.)
    for star in truth:
        data += psf(x, y, star)
    cat = Table(rows=[(i, amp * 0.8, sx + 0.1 * recenter, sy - 0.1 * recenter)
                      for i, (amp, sx, sy) in enumerate(truth, start=1)],
                names=("id", "amp", "x", "y"))
    cat["group_id"] = 1
    mask = (x == 16) & (y == 16)
    image = CCDData(data, error=np.ones_like(data), mask=mask)
    fit = allfit.fit if recenter else groupfit.fit
    results, model, sky = fit(
        psf, image, cat, method="sequential", fitradius=5,
        recenter=recenter, maxiter=35, minpercdiff=0.001, reskyiter=0,
    )
    for col, expected in zip(("amp", "x", "y"), np.asarray(truth).T):
        np.testing.assert_allclose(results[col], expected, atol=0.2 if col == "amp" else 0.005)
    assert np.all(np.isfinite(results["amp_error"]))
    assert np.max(results["chisq"]) < 0.01
    np.testing.assert_allclose(model.data[~mask], (data - 30)[~mask], atol=0.2)
    # allfit reports sky only inside the group cutout.
    fitted = (np.asarray(sky) > 0) & ~mask
    assert np.any(fitted)
    np.testing.assert_allclose((model.data + sky)[fitted], data[fitted], atol=0.2)
