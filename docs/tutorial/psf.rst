Fit the PSF and inspect residuals
=================================

The full pipeline repeats detection and aperture photometry, selects candidate
PSF stars, estimates a shared PSF, and fits the detected sources. The synthetic
image from :doc:`extraction` contains Gaussian stars, so the default Gaussian
PSF is appropriate for this example. The robust option seeds the model from an
aligned median stack and refines it using the original stellar pixels.

.. code-block:: python

    from prometheus import synth
    from prometheus.prometheus import run

    image = synth.tutorial_star_field()
    catalog, model, sky, psf = run(
        image, ndetsigma=3, npsfpix=15, psfrobust=True, native_deblend=True
    )
    print(catalog["x", "y", "psfflux", "psfflux_error"][:5])
    print(f"PSF FWHM: {psf.fwhm():.2f} pixels")
    residual = image.data - sky.data - model.data

``npsfpix`` sets the PSF footprint. The model contains the fitted stellar
signal. In the default sequential mode, subtract the returned spatial
``sky`` map to inspect the full-frame residual. The catalog's ``sky``
column also includes each star's local correction. The tutorial figure
masks bad pixels in the residual display.

.. figure:: ../_static/tutorial/psf-fit.png
   :width: 100%
   :alt: A fitted PSF stamp, the full stellar model, and the corresponding residual image.

   The fitted PSF is shown at stamp scale. The model and residual show the
   full field. The residual uses a tighter, zero-centered intensity scale
   to reveal structure left after subtraction.

A positive residual at a stellar position can indicate an underestimated
flux. A positive-negative dipole can indicate a centroid offset. Compare
residuals around isolated sources and blends when checking a real image.

The C++ sequential fitter uses bilinear interpolation by default for both
fully empirical PSFs and analytic PSFs with an empirical correction. Select
either model when running the pipeline.

.. code-block:: python

    catalog, model, sky, psf = run(image, lookup=True)
    catalog, model, sky, psf = run(image, psfname="empirical")

For an analytic PSF with a lookup correction, catalog flux includes
the analytic integral plus the change in flux inside the rendered PSF
footprint. The correction is evaluated at each fitted source position
and also scales its fitted flux uncertainty.

Both support spatial variation with ``lorder=1``. To use cubic interpolation,
pass ``lookup_korder=3``. The Python sequential fitter handles cubic tables,
and models loaded from FITS honor their stored interpolation order.

Use ``binned="auto"`` to integrate the analytic PSF over each pixel when
the observed PSF is narrow. Prometheus fits a preliminary unbinned Gaussian
to the original PSF-star pixels and enables integration for a FWHM of
2 pixels or less. If the preliminary fit cannot provide a width, it uses
the detection FWHM. This happens before choosing the analytic profile, so
all candidate profiles use the same pixel treatment. The catalog records
the decision in ``PSFBIN``, the width in ``PSFBFWH``, and the estimate's
source in ``PSFBSRC``. Set ``binned=True`` or ``False`` to choose explicitly.
The default is ``False``.

For large sequential fits with a fixed Gaussian, Moffat, or Penny PSF,
the C++ fitter can integrate the analytic profile once on a shared grid.
Each grid entry averages the same 4-by-4 samples over one detector pixel.
Grid entries are spaced 1/32 of a detector pixel apart in offset from the
source centroid. The fitter uses bicubic interpolation to evaluate the
integrated profile and its centroid derivatives. All sources share a
single temporary grid in RAM, capped at about 6.5 MB per fit. Very narrow
Penny wings still use direct integration near the core.

The optional empirical lookup remains separate. With bilinear lookup,
the C++ fitter evaluates the empirical terms at each source's subpixel
offset and weights any spatial terms using the source position on the
detector. The same shared analytic grid can therefore be used across the
detector. The batched C++ flux conversion also applies the empirical
correction at each fitted source position.

Use ``psfname="auto"`` to select an analytic profile before applying an
optional lookup correction.

.. code-block:: python

    catalog, model, sky, psf = run(image, binned="auto", psfname="auto", lookup="auto")
    print(catalog.meta["PSFMOD"])

Automatic model selection fits Gaussian, Moffat, and Penny to the same
aligned median stack. Each model stays fixed at the stack center. The
stack and model are normalized to unit flux on the same unmasked pixels,
so the fit varies only the shape parameters. The comparison uses a
fitting radius of 1.75 times the estimated Gaussian FWHM, limited by the
PSF footprint, unless ``psffitradius`` is supplied. Gaussian is the starting
choice. A more flexible profile replaces it or the current leader if
the absolute residual-flux fraction drops by at least 0.5 percentage
points and 10 percent relative. At least eight PSF stars are required.
If Moffat or Penny wins, its shape is refined on the original pixels
and checked against the stack again before evaluating the lookup.
Penny's wing scale is capped at the smaller of the fitting radius and
PSF footprint radius. ``PSFPWMAX`` records the cap and ``PSFPWCAP`` says
whether the fit reached it. If the refined Penny model reaches the cap
and scores worse than Gaussian on the stack, Prometheus uses Gaussian.
``PSFMREF`` records the refined stack score. The decision, stack star count, and stack
scores are recorded in ``PSFMOD``, ``PSFMN``, ``PSFMGAUS``, ``PSFMMOFF``,
and ``PSFMPEN``. Gaussian remains the pipeline default.

Prometheus builds a constant bilinear lookup correction by fitting the
residuals on the original, unmasked detector pixels. It uses the same
four interpolation weights as the fitter, the image uncertainties, and
robust weights to limit the influence of outliers. Spatially varying and
cubic corrections use aligned residual stacks. Auto mode also tries the
aligned stack if the detector correction substantially worsens the fit.
``PSFLKBLD`` records the builder used for the reported auto decision.

The default is one lookup sample per detector pixel. To add a half-pixel
core to a constant bilinear lookup, pass ``lookup=True, lookup_core=1.0``
or ``lookup="auto", lookup_core=1.0``. The radius is in FWHM units. The
fine correction has full weight inside that radius and fades to zero
over the next half FWHM, limited by the PSF footprint. Both grids are
saved with the PSF. The native sequential and forced fitters support this
lookup, with Python fitting available as a fallback.

Use ``run(image, lookup="auto")`` to let the pipeline decide whether to
keep an empirical correction. It refits each PSF star's flux and centroid
with both models on the same unmasked, sky-subtracted fitting pixels.
The score is the sum of absolute residual counts divided by the fitted
stellar flux on those pixels, expressed as a percentage.

Auto mode keeps the correction if the median score drops by at least
0.5 percentage points and 10 percent relative to the analytic score,
and at least two thirds of the stars improve. It requires at least eight
paired fits for a constant correction or twenty for a spatially varying
one. The comparison uses the PSF stars that built the correction.

The output catalog metadata records the decision in ``PSFLKUSE``, the
number of paired fits in ``PSFLKN``, the median scores in ``PSFLKPRE`` and
``PSFLKPOS``, and the fraction of stars that improved in ``PSFLKFR``.
Use ``lookup=True`` to require the correction or ``lookup=False`` to skip
it. The pipeline defaults to ``lookup=False``.

Continue to :doc:`crowded` to compare simultaneous group fits and sequential
residual fits on overlapping stars. See :doc:`../forced-photometry` for forced
photometry across exposures.
