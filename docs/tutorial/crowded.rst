Fit overlapping stars
=====================

Two stars can leave a single connected patch above the detection threshold.
Deblending can turn that patch into two catalog entries, giving the PSF
fitter two positions to start from. This example compares both detection
settings and fits the same pair with the simultaneous and sequential solvers.

Build a close pair
------------------

The stars are 5.3 pixels apart, about 1.7 times the Gaussian PSF FWHM.
The input and fitting PSFs are identical, and the sky and noise scale are
known. This isolates the effect of the source count and fitting method.

``tutorial_close_pair()`` is available in the development build.
See :ref:`install-from-source` for that build.

.. code-block:: python

    from prometheus import allfit, detection, groupfit, synth

    image, psf, truth = synth.tutorial_close_pair()

``truth`` holds the injected amplitude and position of each star.

Detect one component or two sources
-----------------------------------

Run the same native detector with and without deblending. The example omits
the default smoothing kernel so the comparison uses the original pixel grid.
A significant peak must also have sufficient contrast above the saddle to
be split from its neighbor.

.. literalinclude:: crowded_field.py
   :language: python
   :start-after: # [detect]
   :end-before: # [/detect]
   :dedent: 4

``merged`` contains one detection in this example and ``split`` contains two.
The segmentation images show which pixels were assigned to each catalog
entry. The detection fluxes provide starting amplitudes for PSF fitting.

Fit with two solvers
--------------------

Use the same starting positions, amplitudes, PSF, and fit radius for both
methods. Setting ``group_id`` keeps the pair together in ``allfit``.
The example fixes the additional local sky offset with ``skyfit=False``
and sets a long interval between background updates.

.. literalinclude:: crowded_field.py
   :language: python
   :start-after: # [fit]
   :end-before: # [/fit]
   :dedent: 4

:func:`~prometheus.groupfit.fit` solves for both stars simultaneously.
:func:`~prometheus.allfit.fit` with ``method="sequential"`` uses one shared residual for the entire catalog and updates it after each star and revisits both stars on subsequent sweeps. It solves
amplitude directly by weighted least squares at each trial centroid. Trial
centroid steps are limited to one pixel per axis and accepted when they improve
the local weighted fit. Set ``centroid_steps`` to allow multiple corrections
per visit, for example ``centroid_steps=3``. The solver recomputes the search
direction after an accepted correction and reduces the local step limit if
the observed improvement is less than a quarter of the predicted
improvement. The centroid stays within the initial fitting circle. The
solver updates the shared residual once per visit. It estimates
formal errors per star from the local fitting pixels, holding neighboring
stars and the sky fixed. These errors omit uncertainty from blended neighbors.
For supported analytic PSFs, C++ builds each star's fitting and footprint
pixel lists and updates a full-frame residual directly. Stars that use any
of the same pixels see each other's updates through the residual. The
native call also refreshes the sky and computes the formal uncertainties
and fit statistics. Empirical PSFs and analytic models with lookup
corrections use the Python solver. The sequential
solver defaults to a maximum of 30 sweeps. After each sweep it uses the
unmasked pixels inside each star's fitting radius to estimate the remaining
change in its fitted parameters. By default, stars pause when the projected
amplitude correction is below the larger of 0.5% or 0.1 times the local
amplitude uncertainty, and each fitted coordinate would move by at most
0.005 pixel. Paused stars stay fixed by default. Set ``reactivate=True`` to
check whether changes from the sky or neighbors would move their fit past
these limits and resume fitting if needed. Model subtraction uses the full
PSF footprint. Set ``nofreeze=True`` to keep revisiting every star. The ``niter`` column records the last sweep that visited
each star. In
both cases the source list comes from detection. A one-source fit can
leave another peak in the residual.

With ``skyfit=True``, each star gets a separate sky correction from the
median of unmasked residual pixels in an annulus centered on its input
position. The inner radius is the larger of the fitting radius and two
PSF FWHM, and the annulus is one FWHM wide. Annuli with fewer than 12
usable pixels use the spatial sky alone. Offsets are computed at
initialization and refreshed alongside the spatial background every
``reskyiter`` sweeps. The catalog's ``sky`` column includes each offset.
The sky image contains the spatial map, and ``skyfit=False`` uses that map
alone in the fits.

Sequential fits use ``sky_tolerance=0.1`` by default to pause sky refreshes
once both the spatial map and the local offsets stabilize. Two consecutive
refreshes must pass. The check compares sky maps by region and uses a
conservative bound on the change in each star's fitted parameters from
its sky pixels. The threshold is in units of the noise or formal parameter
uncertainty. A substantial cumulative stellar model change can restart sky
estimation. Set ``sky_tolerance=None`` to use the fixed refresh cadence.

.. figure:: ../_static/tutorial/crowded-field.png
   :width: 100%
   :alt: Close pair, segmentation before and after deblending, and three fit residuals.

   The top row shows the input and segmentation. The bottom row uses the
   same residual scale for a one-source fit and both two-source fits.

The injected flux is the input amplitude multiplied by the unit-amplitude
flux, ``psf.flux()``. The table shows results from Prometheus 1.1.0 with the
stars listed from left to right.

.. list-table::
   :header-rows: 1

   * - Flux (counts)
     - Left star
     - Right star
   * - Injected
     - 801.6
     - 641.3
   * - Simultaneous
     - 930.7
     - 499.2
   * - Sequential
     - 808.0
     - 634.9

In this run, the simultaneous fit assigned too much flux to the left star
and too little to the right. That shows up as a negative residual on the
left and a positive residual on the right. The sequential fit recovered
both injected fluxes to within about 1%. This comparison uses one noise
realization, one set of detection seeds, and a known PSF. For real images,
check the residuals alongside the fitted ``flux`` and ``flux_error`` columns.

Starting both stars at their detection peak pixels (using ``xpeak`` and
``ypeak`` for position and ``peak`` for amplitude) changes the simultaneous
fit to 793.5 and 621.2 counts. In both simultaneous runs, the reported
iteration count reached the 40-iteration limit. Initial positions and
iteration counts are worth checking when a blended fit leaves structure.

For measurements of the same sources across exposures, see
:doc:`../forced-photometry`.
