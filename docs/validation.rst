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

Science-image stacking validation
---------------------------------

.. code-block:: bash

    python validation/coadd.py --output coadd-report.json
    python validation/coadd.py --figure coadd-validation.pdf --save-exposures coadd-mock

The default case injects 121 stars into six rotated and dithered
192-by-192 exposures with independent Gaussian noise, varying errors, a
sloping sky, and masked pixels. It runs native source detection on one
original visit and on both inverse-variance-weighted coadds. Matches are
one-to-one within 1.5 output or detector pixels, as appropriate.

With the default seed, the single visit recovered 85 stars, the bilinear
stack recovered 104, and the Lanczos-3 stack recovered 106. The centroid
RMS was 0.38, 0.26, and 0.25 pixels, respectively. Both stacks had the
same coverage counts under the sampled and exact WCS transforms.
Use the optional figure output to inspect the images and recovery by
brightness. See :doc:`coadd` for stack configuration.

.. figure:: _static/coadd-validation.png
   :alt: A single synthetic exposure, the Lanczos-3 stack, and recovery curves.

   The image panels show the same sky cutout on a shared intensity scale.
   The first visit is projected onto the stack grid for display.

Joint-detection validation
--------------------------

.. code-block:: bash

    python validation/joint_detection.py --output joint-report.json
    python validation/joint_detection.py --figure joint-validation.pdf

The standalone check injects 225 stars into ten shifted and rotated
visits. Each pixel has an independent Gaussian draw with the standard
deviation supplied in its error map. Each visit uses the same PSF for
injection and detection. Images with stars alone and images with noise
alone are passed through the same joint detector as the full simulation.

At the default threshold of 5, the fixed-seed noise-only map has a
standard deviation of 0.928 across pixels covered by all ten visits and
produces zero catalog peaks. The full simulation recovers 163 injections
within one detector pixel and returns two unmatched peaks.

.. figure:: _static/joint-validation.png
   :alt: Synthetic joint significance cutout, pixel histogram, and catalog peak counts.

   Joint score and peak statistics for the standalone validation.

In a separate crowded mock derived from a NIRCam F277W catalog, a
ten-visit simulation with 23,330 injected stars used the same independent
noise prescription. The noise-only map had a width of 0.888 and no
detections at the threshold of 5. The full simulation recovered 22,346
injections. Of its 3,373 unmatched peaks above a score of 15, a
stars-only run produced a comparable count of 3,367. This control shows
why a high score alone is insufficient to distinguish a displaced or
extra peak near a bright star from a separate source.

.. figure:: _static/joint-nircam-gaussian-distributions.png
   :alt: NIRCam joint score histogram and counts of matched and unmatched catalog peaks.

   Pixel and peak statistics from the crowded NIRCam mock. The unit
   Gaussian is shown for comparison with the noise-only map.
