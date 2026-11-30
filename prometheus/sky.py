#!/usr/bin/env python

"""SKY.PY - Sky estimation algorithms

"""

__authors__ = 'David Nidever <dnidever@montana.edu?'
__version__ = '20210913'  # yyyymmdd

import numpy as np
from astropy.stats import SigmaClip

try:
    from ._models_cpp import estimate_background
except ImportError:
    estimate_background = None


def _require_sep():
    try:
        import sep
    except ImportError as exc:
        raise ImportError("Install theprometheus[sep] to use the SEP backend") from exc
    return sep


def _native_background(data, mask, box_size):
    if estimate_background is None:
        raise ImportError("Build the Prometheus C++ extension to use native sky estimation")
    mask = np.empty(0, dtype=bool) if mask is None else mask
    bx, by = box_size
    return estimate_background(data, mask, bx, by)


def nativesky(image, box_size=(64, 64)):
    """Estimate a masked, spatially varying sky on an (x, y) pixel mesh.

    Samples in each mesh are clipped using the median absolute deviation.
    The mesh interpolates linearly across the image. Fully masked meshes
    use the median of the valid mesh estimates.
    """
    return _native_background(image.data, image.mask, box_size)


def sepsky(image,box_size=(64,64),filter_size=(3,3)):
    """ Estimate sky background using sep."""

    # Check if the data is "sep ready"

    data = image.sepready(image.data)
    if image.mask is not None:
        mask = image.sepready(image.mask)
    else:
        mask = None
        
    #image.native()  # make sure the arrays use native byte-order
    
    ## Background subtraction with SEP
    ##  measure a spatially varying background on the image
    #if image.data.flags['C_CONTIGUOUS']==False:
    #    data = image.data.copy(order='C')
    #    mask = image.mask.copy(order='C')
    #else:
    #    data = image.data
    #    mask = image.mask
    bkg = _require_sep().Background(data, mask=mask, bw=box_size[0], bh=box_size[1], fw=filter_size[0], fh=filter_size[1])
    return bkg.back()

def photutilsky(image, box_size=(50,50), filter_size=(3,3)):
    """ Estimate sky background using photutils."""

    sigma_clip = SigmaClip(sigma=3.)
    bkg_estimator = MedianBackground()
    from photutils.background import Background2D, MedianBackground, MADStdBackgroundRMS

    bkg = Background2D(image.data, box_size, mask=image.mask, filter_size=filter_size,
                       sigma_clip=sigma_clip)
    return bkg.background
