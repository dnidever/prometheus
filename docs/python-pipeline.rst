Run from Python
===============

:func:`~prometheus.prometheus.run` detects sources, measures aperture fluxes,
estimates the PSF, and fits the sources. Pass a FITS filename or a
:class:`~prometheus.ccddata.CCDData` object.

.. code-block:: python

    from prometheus import load_example, run

    image = load_example("nircam")  # Or pass the filename of a calibrated FITS image.
    catalog, model, sky, psf = run(image, npsfpix=15, verbose=True)

The four outputs are the fitted source catalog, the stellar model image,
the fitted sky map, and the fitted PSF. The pipeline fits the catalog
sequentially with one shared residual by default. Use ``fitmethod="group"``
for grouped fitting, or ``--fitmethod group`` on the command line. The pipeline
offers Gaussian, Moffat, Penny, and Gausspow analytic models.

With the native detector, the first pass finds candidate PSF stars at a
threshold of at least 3 sigma. The pipeline then detects sources again on
the original image with the fitted PSF as its filter. The second pass uses
``ndetsigma`` (default 1.5). Both passes apply the aperture S/N cut
``snrthresh`` (default 5). Set ``psf_detection="gaussian"`` to use a
circular filter with the measured FWHM, or ``psf_detection=None`` for a
single pass. Set ``det_filtered_noise=True`` to calibrate thresholds using
the scatter after filtering.

The sequential fitter keeps per-star sky corrections in the catalog's
``sky`` column. The returned sky image is the spatial sky map. See
:doc:`tutorial/crowded` for the local sky and convergence controls.

Enable deblending and robust PSF estimation with the following options.

.. code-block:: python

    catalog, model, sky, psf = run(
        "image.fits", native_deblend=True, psfrobust=True
    )

Deblending splits touching detections at significant peaks. Robust PSF
estimation seeds the analytic model from an aligned median stack of candidate
stars and refines its shape using Huber-loss fits to the individual stars.

See :doc:`tutorial/extraction` for individual pipeline steps, or
:doc:`tutorial/psf` for plotting the fitted PSF and a full-frame residual.
