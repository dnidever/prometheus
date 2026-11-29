"""Morphology measurements on background-subtracted, unsmoothed pixels."""

import numpy as np

try:
    from ._models_cpp import measure_morphology
except ImportError:
    measure_morphology = None

EDGE = 1
MASKED = 2
EMPTY = 4
NEIGHBOR = 8
UNRESOLVED = 16


def measure(image, objects, radius=6.0, *, segmentation=None,
            psf_fwhm=None, background=None):
    """Return the detection catalog with morphology columns appended.

    The circular window is centered on each catalog's x/y position. Positive
    sky-subtracted pixels determine the centroid, second moments, and observed
    half-light radius inside the window. Supply a segmentation image to exclude
    pixels labeled with another source ID, or a circular Gaussian PSF FWHM to
    subtract its variance from the shape moments. The half-light radius remains
    an observed, window-limited measurement. Axes are in pixels and angles in
    radians. morph_flags combines EDGE, MASKED, EMPTY, NEIGHBOR and UNRESOLVED.
    """
    if measure_morphology is None:
        raise ImportError("Build the Prometheus C++ extension to measure morphology")
    if psf_fwhm is not None and (not np.isfinite(psf_fwhm) or psf_fwhm <= 0):
        raise ValueError("PSF FWHM must be positive and finite")
    if segmentation is None:
        segmentation = np.empty(0, dtype=np.int64)
        ids = np.zeros(len(objects), dtype=np.int64)
    else:
        if "id" not in objects.colnames:
            raise ValueError("A segmentation map requires catalog source IDs")
        ids = np.asarray(objects["id"], dtype=np.int64)
        if np.any(ids <= 0) or np.unique(ids).size != ids.size:
            raise ValueError("Segmentation source IDs must be unique and positive")
    if background is None:
        background = image.sky
    mask = np.empty(0, dtype=bool) if image.mask is None else image.mask
    coords = np.column_stack((objects["x"], objects["y"]))
    sigma = 0.0 if psf_fwhm is None else psf_fwhm / np.sqrt(8 * np.log(2))
    values = measure_morphology(image.data, background, mask, coords,
                                segmentation, ids, radius, sigma)
    out = objects.copy()
    for i, name in enumerate(("x", "y", "a", "b", "theta", "ellipticity",
                              "rhalf", "flux", "npix", "flags")):
        column = values[:, i]
        if name == "npix":
            column = np.nan_to_num(column, nan=0).astype(int)
        elif name == "flags":
            column = column.astype(int)
        out["morph_" + name] = column
    return out
