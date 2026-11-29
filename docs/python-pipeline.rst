Run from Python
===============

:func:`~prometheus.prometheus.run` detects sources, measures aperture fluxes,
estimates the PSF, and fits the sources. Pass a FITS filename or a
:class:`~prometheus.ccddata.CCDData` object.

.. code-block:: python

    from prometheus.prometheus import run

    catalog, model, sky, psf = run("image.fits", psfname="gaussian", verbose=True)

The four outputs are the fitted source catalog, the stellar model image,
the sky from the fitting cutouts, and the fitted PSF. The pipeline offers
Gaussian, Moffat, Penny, and Gausspow analytic models.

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
