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
put data and errors on a common photometric scale.

Background and outliers
-----------------------

Set ``subtract_sky=True`` to remove each visit's sky before stacking. By
default this uses the exposure's own sky: a ``SKY`` extension, an array you
supplied, or its sky function (the native 64-pixel mesh). Pass
``sky_box_size`` to use the native mesh estimator with a larger mesh, one
integer or ``(x, y)`` in input pixels. Large meshes of a few hundred pixels
keep galaxy halos and diffuse light. You can also pass a function that takes
the exposure and returns its sky array.

Set ``reject_outliers=True`` to remove cosmic rays, satellite trails,
moving objects and other artefacts present in a single visit. A first pass
builds a reference stack that leaves out each pixel's brightest
contribution, and also its faintest where at least four visits overlap. A
second pass resamples every visit again and drops pixels that exceed the
reference by more than ``outlier_nsigma`` (default 5) times the combined
error plus ``outlier_fraction`` (default 2) times the local peak of the
background-subtracted reference. The fractional term keeps the cores of
stars from visits with better seeing. Rejected areas grow by
``outlier_grow`` pixels (default 2, enough for Lanczos ringing). Where all
contributions to a pixel are rejected, the least deviant one is kept, so
rejection never opens holes. Pixels covered by a single visit are not
tested. Use ``outlier_sides="both"`` to also reject pixels that fall below
the reference.

.. code-block:: python

    stack, coverage, rejected = coadd(
        visits, resampling="lanczos", subtract_sky=True, sky_box_size=256,
        reject_outliers=True, return_coverage=True, return_rejected=True,
    )

``rejected`` counts the visit pixels removed at each output pixel and
``coverage`` counts those kept. Rejection takes about twice to three
times as long as a single pass.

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

Colour images
-------------

``rgb_image`` makes an 8-bit colour composite from three aligned stacks
with the asinh stretch of Lupton et al. (2004), which keeps colours
faithful and lets bright regions saturate to their own hue. Give the bands
from red to blue on one output grid. Masked pixels show as black.

.. code-block:: python

    from prometheus import coadd, rgb_image

    grid = dict(output_wcs=wcs, shape=(2400, 2400), resampling="lanczos",
                subtract_sky=True, sky_box_size=512, reject_outliers=True)
    g, r, i = (coadd(visits[band], flux_scales=scales[band], **grid)
               for band in "gri")
    rgb = rgb_image(i, r, g, scales=(1., 1.1, 1.5), filename="color.png")

``scales`` balances the colours, ``stretch`` sets where the stretch turns
from linear to logarithmic (by default a few times the sky noise), and a
larger ``Q`` shows more of the bright end. Writing a file needs Pillow or
matplotlib.
