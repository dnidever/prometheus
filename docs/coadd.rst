Stacking exposures
==================

Use ``prometheus.coadd`` to resample actual science images onto a common
celestial grid, then run detection on the stack. Inputs can be Prometheus
``CCDData`` images or FITS paths with a two-dimensional celestial WCS.

.. code-block:: python

    from prometheus import coadd
    from prometheus.detection import detect

    image, coverage = coadd(
        files, projection="spline", method="ivar", return_coverage=True,
    )
    sources = detect(image)

The default spline projection samples the full WCS and validates a
direct mapping from output pixels to detector pixels. Visits that fail
validation use the full transform. Set ``projection="exact"`` to evaluate
the full WCS throughout.

By default, the stack covers the input footprints on a TAN grid. You can
set ``center=(ra, dec)`` in degrees, ``pixel_scale`` in arcseconds,
``rotation`` in degrees, and ``shape=(rows, columns)`` for a fixed cutout.
To align with an existing image, pass its WCS as ``output_wcs`` and
provide ``shape`` if the WCS does not already specify it.

Choose ``method="ivar"`` for inverse-variance weighting, ``method="mean"``
for an arithmetic mean, or ``method="sum"`` for a sum. Optional
``weights`` multiply each exposure's contribution. Use ``flux_scales`` to
put data and errors on a common photometric scale. Set
``subtract_sky=True`` to remove each visit's sky before stacking.

Set ``resampling="bilinear"`` (the default) or ``resampling="lanczos"`` for
Lanczos-3, which uses the compiled extension when available. Both kernels account for masked or missing input pixels and
preserve surface brightness. Lanczos-3 uses a wider kernel and can ring
near sharp features.

You can pass a list of in-memory ``CCDData`` exposures in the same way as
a list of paths.

.. code-block:: python

    stack = coadd([visit1, visit2], resampling="lanczos", method="ivar")

The stack propagates input errors assuming independent pixels
within each exposure. Interpolation correlates neighboring output pixels,
so the error image alone does not calibrate the significance of
filtered detections. Pixels with no contributors are masked.
