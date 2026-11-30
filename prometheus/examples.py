"""Load real astronomical images bundled with Prometheus."""

import gzip
from importlib.resources import files

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from .ccddata import CCDData, poissonnoise


_EXAMPLES = {
    "nircam": "nircam-f277w.fits.gz",
    "decam": "decam-r.fits.gz",
}


def load_example(name="nircam"):
    """Return a bundled astronomical image as a Prometheus CCDData object.

    Parameters
    ----------
    name : {"nircam", "decam"}
        Choose a cutout of the JWST/NIRCam F277W exposure or the full
        Blanco/DECam r-band S30 chip. The default is "nircam".

    Returns
    -------
    CCDData
        Science pixels, per-pixel uncertainties, bad-pixel mask, and sky WCS.
        NIRCam uses the archive uncertainty plane. DECam uncertainties are
        computed from the science signal, gain, and read noise.
    """
    key = str(name).lower()
    if key not in _EXAMPLES:
        raise ValueError(f"Unknown example {name!r}. Choose from: {', '.join(_EXAMPLES)}")
    resource = files("prometheus").joinpath("data").joinpath(_EXAMPLES[key])
    with resource.open("rb") as compressed:
        with gzip.GzipFile(fileobj=compressed) as stream, fits.open(stream, memmap=False) as hdus:
            header = hdus[0].header.copy()
            data = np.array(hdus[0].data, dtype=float)
            mask = ~np.isfinite(data)
            if key == "nircam":
                error = np.array(hdus["ERR"].data, dtype=float)
                mask |= hdus["MASK"].data.astype(bool)
                gain, read_noise = 1.0, 0.0
            else:
                gain = float(header["GAIN"])
                read_noise = float(header["RDNOISE"]) / gain
                error = poissonnoise(data, gain=gain, rdnoise=read_noise)
    return CCDData(data, error=error, mask=mask, meta=header, wcs=WCS(header, fix=False),
                   unit=header["BUNIT"], gain=gain, rdnoise=read_noise)
