Photometry workflows
====================

Run the full pipeline
---------------------

:func:`~prometheus.prometheus.run` detects sources, measures aperture fluxes,
estimates the point spread function (PSF), and fits the sources. It returns
a fitted catalog, a stellar model image, the sky image, and the fitted PSF.

.. code-block:: python

    from prometheus.prometheus import run

    catalog, model, sky, psf = run("image.fits")
    catalog, model, sky, psf = run(
        "image.fits", psfrobust=True, native_deblend=True
    )

Both options in the second call are opt-in. Use ``native_deblend=True`` to
split touching detections at significant peaks. Use ``psfrobust=True`` to
seed the analytic PSF from an aligned median stack of candidate stars, then
refine its shape using Huber-loss fits to the individual stars. The pipeline
offers Gaussian, Moffat, Penny, and Gausspow analytic models.

Measure individual stages
-------------------------

The native background, detection, morphology, and aperture routines use the
image's bad-pixel mask. The background estimator clips outliers on a
64-by-64-pixel mesh by default, then interpolates to the full image.
Detection uses that sky estimate and the image errors to identify sources
above the requested significance threshold.

.. code-block:: python

    from prometheus import aperture, detection, morphology
    from prometheus.ccddata import CCDData

    image = CCDData.read("image.fits")
    objects, segments = detection.detect(
        image, nsigma=3.0, native_deblend=True, segmentation_map=True
    )
    shapes = morphology.measure(image, objects, radius=6, segmentation=segments)
    fluxes = aperture.aperphot(image, objects, aper=(3, 5), robust=True)

Morphology is measured in a separate pass. The segmentation map excludes
pixels assigned to other sources from the morphology measurement.
Measurements include centroids, second moments, and the observed half-light
radius within the measurement window.

Robust aperture photometry adds ``flux_robust_aper1``,
``area_robust_aper1``, and ``flag_robust_aper1`` alongside the ordinary
columns for the first aperture, with corresponding columns for the other
apertures. It sums pixels in the central core directly. Farther out it
compares the mean flux per unit area in each sector with the median
across sectors to reject unusually bright sectors. It multiplies the median
of the retained sector means by the ring area. The robust flux is reported
as NaN when too few sectors remain in a ring.
The ordinary aperture flux is still available as ``flux_aper1``.

Fit crowded fields and multiple exposures
-----------------------------------------

:func:`~prometheus.groupfit.fit` fits overlapping sources simultaneously
within a group. :func:`~prometheus.allfit.fit` processes the image's source
catalog and also offers ``method="sequential"``, which cycles through the
sources and updates a shared residual image after each fit.

:func:`~prometheus.forced.forced` measures sources across multiple
exposures. First run Prometheus on each FITS image to generate the
companion ``_prometheus.fits`` file containing its source catalog and PSF.
The input images need a WCS and a ``DATE-OBS`` header. The routine can build
a master catalog or use one supplied with ``mastertab=``.

.. code-block:: python

    from prometheus.forced import forced

    sources, measurements = forced(["visit1.fits", "visit2.fits"])
