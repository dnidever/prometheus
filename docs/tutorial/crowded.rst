Fit overlapping stars
=====================

Two stars can leave a single connected patch above the detection threshold.
Deblending can turn that patch into two catalog entries, giving the PSF
fitter two positions to start from. This example compares both detection
settings and fits the same pair with the simultaneous and sequential solvers.

Download :download:`crowded_field.py <crowded_field.py>` to reproduce the
figure and print the fitted fluxes.

.. code-block:: bash

    python -m pip install "theprometheus>=1.1.0"
    python crowded_field.py crowded-field.png

Build a close pair
------------------

The stars are 5.3 pixels apart, about 1.7 times the Gaussian PSF FWHM.
The input and fitting PSFs are identical, and the sky and noise scale are
known. This isolates the effect of the source count and fitting method.

.. code-block:: python

    import numpy as np
    from prometheus import allfit, detection, groupfit, models
    from prometheus.ccddata import CCDData

.. literalinclude:: crowded_field.py
   :language: python
   :start-after: # [simulate]
   :end-before: # [/simulate]
   :dedent: 4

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
:func:`~prometheus.allfit.fit` with ``method="sequential"`` updates the shared
residual after each star and revisits both stars on subsequent sweeps. In
both cases the source list comes from detection. A one-source fit can
leave another peak in the residual.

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
