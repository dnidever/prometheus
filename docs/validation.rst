Synthetic validation
====================

Run the standalone validation suite from a source checkout with Prometheus
installed and its C++ extension available.

.. code-block:: bash

    python validation/run.py --output validation-report.json

The suite runs the photometry pipeline on synthetic images with known fluxes,
positions, and sky. It checks source recovery, median absolute flux error,
centroid RMS, and the expected PSF and lookup settings. Its JSON report
includes signed flux bias by brightness and subpixel position. A failed
accuracy or recovery limit produces a nonzero exit status.

The subpixel-core test trains its PSF on a separate synthetic image and
compares the analytic and lookup-corrected profiles on held-out stars.
Use the same seed to compare the standard lookup with the fine core.

.. code-block:: bash

    python validation/run.py --case subpixel-core --seed 901
    python validation/run.py --case subpixel-core --seed 901 --lookup-core 1.0

See :doc:`tutorial/psf` for the lookup options and :doc:`forced-photometry`
for multi-exposure fitting.

Multi-exposure validation
-------------------------

.. code-block:: bash

    python validation/forced.py --output forced-report.json

This simulation uses ten rotated and dithered exposures and 225 stars with
independent fluxes and linear proper motions. The report records flux and
astrometric recovery, convergence, and scratch cleanup. Increase image
dimensions with ``--size`` or select the parent for temporary images and
residual files with ``--scratch-dir``. Use ``--ram-budget-mib 0`` to
exercise the memory-mapped path for every exposure.
