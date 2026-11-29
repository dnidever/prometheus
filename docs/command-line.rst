Run from the command line
=========================

Run PSF photometry on a calibrated FITS image with the ``prometheus`` command.
The ``-v`` option displays progress.

.. code-block:: bash

    prometheus image.fits -v 1

With the default output name, Prometheus writes ``image_prometheus.fits``.
This file contains the fitted source catalog and PSF, along with the stellar
model and fitting sky images. Run ``prometheus --help`` for the options
available in your installed version.

For programmatic access to the catalog and model, see :doc:`python-pipeline`.
