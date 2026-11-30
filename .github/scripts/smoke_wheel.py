"""Exercise the installed extension outside the source tree."""

from importlib.metadata import version
import sys

import numpy as np

import prometheus
from prometheus import aperture, detection
from prometheus.ccddata import CCDData
from prometheus.models import PSFGaussian, native_available

assert version("theprometheus") == prometheus.__version__
assert native_available, "The wheel failed to load its C++ model extension"

y, x = np.mgrid[:40, :40]
psf = PSFGaussian([1.2, 1.3, 0.0], npix=15)
data = 20.0 + psf(x, y, [100.0, 17.3, 19.7])
image = CCDData(data, error=np.ones_like(data))
np.testing.assert_allclose(image.sky, 20.0, atol=0.01)

catalog = detection.detect(image, nsigma=3)
assert len(catalog) == 1
np.testing.assert_allclose([catalog["x"][0], catalog["y"][0]], [17.3, 19.7], atol=0.15)
measured = aperture.aperphot(image, catalog)
assert np.isfinite(measured["fluxerr_auto"][0]) and measured["flux_auto"][0] > 0

for optional in ("photutils", "matplotlib", "skimage", "pandas", "dill", "dlnpyutils"):
    assert optional not in sys.modules, f"Native photometry imported {optional}"
