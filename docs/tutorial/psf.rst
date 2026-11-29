Fit the PSF and inspect residuals
=================================

The full pipeline repeats detection and aperture photometry, selects candidate
PSF stars, estimates a shared PSF, and fits the detected sources. The synthetic
image from :doc:`extraction` contains Gaussian stars, so the default Gaussian
PSF is appropriate for this example. The robust option seeds the model from an
aligned median stack and refines it using the original stellar pixels.

.. code-block:: python

    from prometheus.ccddata import CCDData
    from prometheus.prometheus import run

    image = CCDData.read("star-field.fits")
    catalog, model, sky, psf = run(
        image, ndetsigma=3, npsfpix=15, psfrobust=True, native_deblend=True
    )
    print(catalog["x", "y", "psfflux", "psfflux_error"][:5])
    print(f"PSF FWHM: {psf.fwhm():.2f} pixels")
    residual = image.data - image.sky - model.data

``npsfpix`` sets the PSF footprint. The model contains the fitted stellar
signal. For a full-frame residual, subtract the continuous background in
``image.sky``. The returned ``sky`` contains local background estimates on the
fitting cutouts. The tutorial figure masks bad pixels in the residual display.

.. figure:: ../_static/tutorial/psf-fit.png
   :width: 100%
   :alt: A fitted PSF stamp, the full stellar model, and the corresponding residual image.

   The fitted PSF is shown at stamp scale. The model and residual show the
   full field. The residual uses a tighter, zero-centered intensity scale
   to reveal structure left after subtraction.

A positive residual at a stellar position can indicate an underestimated
flux. A positive-negative dipole can indicate a centroid offset. Compare
residuals around isolated sources and blends when checking a real image.

Continue to :doc:`crowded` to compare simultaneous group fits and sequential
residual fits on overlapping stars. See :doc:`../forced-photometry` for forced
photometry across exposures.
