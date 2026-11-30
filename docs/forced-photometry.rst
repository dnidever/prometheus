Forced photometry across exposures
==================================

Use :func:`~prometheus.forced.forced` to measure a common list of sources
across multiple exposures. Each input FITS image needs a celestial WCS, a
``DATE-OBS`` keyword, and a companion ``_prometheus.fits`` file containing
the image's source catalog and PSF. Dithered and rotated images can be
fit on their original pixel grids.

First run :doc:`command-line` on each input image to generate its companion
file.

.. code-block:: bash

    prometheus visit1.fits visit2.fits visit3.fits -v 1

Then pass the original image filenames to the forced photometry routine.

.. code-block:: python

    from prometheus.forced import forced

    files = ["visit1.fits", "visit2.fits", "visit3.fits"]
    sources, measurements = forced(files, fitpm=False)

With ``fitpm=False``, each source has one fitted sky position across all
exposures. Each exposure has its own fitted flux for that source. The fitter
keeps a residual image per exposure and accumulates centroid corrections
from each exposure before updating the common sky positions. After the final
astrometric update it fits fluxes at the adopted positions.

To allow linear proper motion, use ``fitpm=True`` (the default).

.. code-block:: python

    sources, measurements = forced(files, fitpm=True, minfitpm=3, mindeltat=365.25)

The default motion fit requires at least three distinct observation times
spanning at least 365.25 days for each source. Sources with insufficient
coverage use a single sky position. ``cenra`` and ``cendec`` are in degrees
at the reference epoch, which is the mean observation time unless
``refepoch`` is set to an Astropy ``Time``. The reference epoch is recorded
in ``sources.meta["refepoch_jd"]``. The ``cenpmra`` and ``cenpmdec`` columns
hold μₐ cos δ and μδ in milliarcseconds per year. Use ``pm_fitted`` to check
which sources had their motion fit.

The fitter builds a master source list from the companion catalogs by
default. Pass an Astropy table or a table filename with ``mastertab=`` to
supply a list with ``ra`` and ``dec`` columns in degrees. The first return
value has one row per source. The second has one row per source and
exposure with initial field coverage, including the projected sky and pixel
coordinates, flux, and flux uncertainty at the final solution. The fit
uses the supplied WCS and PSFs as fixed inputs.

For analytic and bilinear empirical PSFs, the C++ exposure fitter moves the
stellar models on the residual image and then fits each source's flux and
centroid correction. This includes analytic PSFs with bilinear lookup
corrections and optional fine cores. Astropy applies the supplied WCS, and the shared astrometry
combines the results from all exposures. Companion PSFs saved with cubic
interpolation use the Python exposure fitter.
