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

The star-core tolerance counts only reference light at least 3 sigma
above the reference noise, so it does not blunt rejection on blank sky,
and it also protects smooth bright light such as galaxy disks when flux
scales differ by a few percent. Faint, wide artefacts such as the wings of
satellite trails are below the per-pixel threshold. Set
``outlier_smooth`` to a box size in pixels (e.g. 9) to also reject areas
whose mean excess over the box is significant. The significance is a
robust z-score among the box means of each visit's 256-pixel tile, which
absorbs noise correlated by resampling and small sky differences.

Satellite trails also have wide wings too faint for either test. Set
``trail_grow`` to a width in pixels (e.g. 40) to widen long, straight
groups of rejected pixels (at least 80 pixels long and 2.5 times longer
than wide within a 256-pixel tile) by that much on each side and at both
ends. Short pieces of a trail that only clip a tile corner are not
widened.

Matching backgrounds
--------------------

Detectors and exposures rarely agree exactly on the sky level, which
leaves seams in the stack. Set ``match_background=True`` to remove one
constant offset per visit so that overlapping visits agree. Each visit is
resampled once more, with bilinear interpolation, onto a grid binned by
``match_binning`` pixels (default 8). The offsets are then solved in
memory. A robust weighted least-squares solve, with each binned pixel's
sky as a free parameter, finds all offsets at once. Each refinement step
then moves every visit halfway toward the median difference from the
weighted mean of the other visits that overlap it, for at most
``match_iterations`` steps. The offsets average to zero, weighted by
footprint, so the overall sky level is kept. Set it with ``subtract_sky``
first. ``return_offsets=True`` returns the offset removed from each input
exposure, in output units, after any coverage and rejection maps.

Set ``match_order=1`` to fit a plane to each visit instead of a constant.
This also removes gradients within a detector, such as scattered light from
a bright source just off the chip, which a constant leaves behind (and
which outlier rejection would otherwise partly reject). Slopes that the
overlaps constrain poorly, for example along a narrow overlap strip, are
damped toward zero. Only differences between visits are measured, so a
slope common to every visit stays in the stack, like the overall sky level.
With ``match_order=1``, ``return_offsets=True`` gives an ``(n, 3)`` array:
each visit's level at its center and its slopes per output pixel in x and
y.

Matching only works where visits overlap. Visits that share no sky with
the others keep their own level. For a galaxy that fills a detector, a
mesh sky (``sky_box_size``) removes part of the galaxy. Subtract a single
level per detector (for example a clipped median) and then match.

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
