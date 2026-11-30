Estimate the sky and detect sources
===================================

Create the tutorial star field with :func:`prometheus.synth.tutorial_star_field`.
It returns a ``CCDData`` image with a sloping sky, stars of different brightness,
per-pixel errors, and a bad-pixel mask.

``tutorial_star_field()`` is available in the development build.
See :ref:`install-from-source` for that build.

.. code-block:: python

    from prometheus import detection, synth

    image = synth.tutorial_star_field()
    sky = image.sky
    objects, segments = detection.detect(
        image, nsigma=3, native_deblend=True, segmentation_map=True
    )
    print(objects["id", "x", "y", "flux"][:5])

For a calibrated FITS image, replace the call to ``tutorial_star_field()``
with :meth:`~prometheus.ccddata.CCDData.read`.

The default sky estimator measures the background in 64-by-64-pixel boxes
and interpolates it across the image. The native detector uses the sky,
error image, and mask to identify sources. ``nsigma`` sets the significance threshold,
and ``native_deblend`` allows touching detections with significant peaks to
split. The segmentation image uses the catalog's source IDs to label pixels.
The native detector smooths the sky-subtracted image with a Gaussian whose
width is set by ``fwhm``. Set ``filtered_noise=True`` to calibrate the
threshold against the measured scatter of the filtered image on a
128-pixel mesh. The pipeline exposes these options as ``detfwhm`` and
``det_filtered_noise``. :func:`~prometheus.run` estimates the PSF from a seed detection
pass and redetects on the input image with a sampled PSF kernel by default
when using native detection. Set ``psf_detection=None`` for a single pass. Use
``psf_detection="gaussian"`` to use a circular Gaussian of the measured
FWHM for the second pass. For a spatially varying PSF, the detection
kernel samples it at the center of the image.

.. figure:: ../_static/tutorial/extraction.png
   :width: 100%
   :alt: A smooth sloping sky estimate and a star field with detection circles.

   The estimated sky follows the gradient in the synthetic image. Circles
   mark detected source centroids on the sky-subtracted image.

Continue to :doc:`measurements` with the same image, catalog, and segmentation map.
