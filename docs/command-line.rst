Run from the command line
=========================

Run PSF photometry on a calibrated FITS image with the ``prometheus`` command.
The ``-v`` option displays progress.

.. code-block:: bash

    prometheus image.fits -v 1

The default native detector estimates a PSF and then uses it to detect
sources again. The pipeline fits the full catalog sequentially. To fit
overlapping stars simultaneously in groups, use ``--fitmethod group``.

Use ``--lookup`` to add an empirical correction to the analytic PSF, or
``--psf empirical`` to use a fully empirical PSF. Both use bilinear
interpolation by default. Select ``--lookup-interpolation cubic`` for
cubic interpolation. Use ``--lookup-auto`` to keep an empirical correction
only when it improves the PSF-star fits. Add ``--lookup-core 1.0``
to use half-pixel spacing in the core of a constant bilinear lookup. Use ``--psf auto`` to compare
Gaussian, Moffat, and Penny before deciding on the lookup table. Use
``--binned-auto`` to enable pixel integration for narrow PSFs before
comparing profiles, or ``--binned`` to require it.

With the default output name, Prometheus writes ``image_prometheus.fits``.
This file contains the fitted source catalog and PSF, along with the stellar
model and fitting sky images. Run ``prometheus --help`` for the options
available in your installed version.

For programmatic access to the catalog and model, see :doc:`python-pipeline`.
