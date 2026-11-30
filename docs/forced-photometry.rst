Forced photometry across exposures
==================================

Use :func:`~prometheus.forced.forced` to measure a common list of sources
across multiple exposures. This workflow uses the ``legacy`` extra described
in :doc:`install`. Each input FITS image needs a WCS and a
``DATE-OBS`` header.

First run :doc:`command-line` on each image to generate the companion
``_prometheus.fits`` file containing its source catalog and PSF.

.. code-block:: bash

    prometheus visit1.fits visit2.fits -v 1

Then pass the original image filenames to the forced photometry routine.

.. code-block:: python

    from prometheus.forced import forced

    sources, measurements = forced(["visit1.fits", "visit2.fits"])

The routine builds a master catalog from the companion files by default.
Pass an existing master table with ``mastertab=``. The first return value
contains one row per source, and the second contains individual exposure
measurements.
