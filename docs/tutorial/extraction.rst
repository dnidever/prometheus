Estimate the sky and detect sources
===================================

This tutorial uses a synthetic FITS image with a sloping sky, stars of different
brightness, and a small bad-pixel mask. Download :download:`star_field.py
<star_field.py>` and run it to create the FITS file and reproduce the figures in
all three tutorial pages.

.. code-block:: bash

    python -m pip install "theprometheus>=1.1.0"
    python star_field.py example-output
    cd example-output

The script uses a fixed random seed. It writes ``star-field.fits`` with the
image, per-pixel errors, and mask. For a calibrated image of your own, read
the file with :meth:`~prometheus.ccddata.CCDData.read` or construct a
``CCDData`` object from your science, error, and mask arrays.

.. code-block:: python

    import numpy as np
    from astropy.io import fits

    path = "star-field.fits"

.. literalinclude:: star_field.py
   :language: python
   :start-after: # [image]
   :end-before: # [/image]
   :dedent: 4

Here ``path`` is the output FITS filename. The following snippet reads that
file, computes its sky, and requests both a source catalog and a segmentation
image.

.. code-block:: python

    from prometheus import detection
    from prometheus.ccddata import CCDData

    image = CCDData.read("star-field.fits")
    sky = image.sky
    objects, segments = detection.detect(
        image, nsigma=3, native_deblend=True, segmentation_map=True
    )
    print(objects["id", "x", "y", "flux"][:5])

The default sky estimator measures the background in 64-by-64-pixel boxes
and interpolates it across the image. The native detector uses the sky,
error image, and mask to identify sources. ``nsigma`` sets the significance threshold,
and ``native_deblend`` allows touching detections with significant peaks to
split. The segmentation image uses the catalog's source IDs to label pixels.

.. figure:: ../_static/tutorial/extraction.png
   :width: 100%
   :alt: A smooth sloping sky estimate and a star field with detection circles.

   The estimated sky follows the gradient in the synthetic image. Circles
   mark detected source centroids on the sky-subtracted image.

Continue to :doc:`measurements` with the same image, catalog, and segmentation map.
