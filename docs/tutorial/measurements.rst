Measure shapes and aperture fluxes
==================================

Use the image, detection catalog, and segmentation map from
:doc:`extraction`. Pass the segmentation map to morphology to exclude pixels
assigned to other sources. The measurement window sets the region used for
centroids, shape moments, and the observed half-light radius.

.. code-block:: python

    from prometheus import aperture, morphology

.. literalinclude:: star_field.py
   :language: python
   :start-after: # [measurements]
   :end-before: # [/measurements]
   :dedent: 4

The aperture radii in this example are 3 and 5 pixels. The suffix ``aper2``
refers to the second radius. With ``robust=True``, the result includes a second
flux estimate that uses annular sectors to reduce the influence of bright
contaminants outside the core. Inspect the corresponding flag column along
with the flux. The robust method sums the aperture core directly and divides
each outer ring into sectors. It rejects unusually bright sectors and
multiplies the median retained sector mean by the ring area. A robust
estimate can be NaN when too few usable sectors remain.

.. figure:: ../_static/tutorial/measurements.png
   :width: 100%
   :alt: Moment ellipses over stars and a scatter plot of ordinary versus robust aperture flux.

   The ellipses show the orientation and relative size of the measured
   second moments. The aperture comparison shows positive, finite fluxes
   only. The dashed line marks equal flux, and color indicates whether a
   robust measurement flag was set.

Continue to :doc:`psf` to fit a PSF and examine the residual image.
