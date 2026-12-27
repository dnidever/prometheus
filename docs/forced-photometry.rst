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

A source leaves the iterative fit after passing both tests on two consecutive
sweeps. A sweep that fails either test resets the consecutive count.

- **Position.** The shift at the reference epoch plus the magnitude of the change in proper
  motion projected over the time to the farthest exposure must be
  less than ``position_tolerance`` (default 0.001 arcsec, or 1 mas). With
  proper-motion fitting disabled, only the reference-epoch shift enters
  this test.
- **Flux.** In every exposure, the absolute change in fitted PSF amplitude
  must be at most ``flux_tolerance`` times the largest of the current
  amplitude, its uncertainty, and 1 count. The default factor is 0.001
  (0.1%).

These absolute tolerances suit bright, isolated sources. A faint source in
a crowded field can have centroid errors of tens of mas, and its fit moves
by a few mas each sweep as its neighbours are refitted, so it may never get
below 1 mas and instead runs to ``maxiter``. Set ``relative_tolerance`` (for
example 0.1) to also accept changes below that fraction of the source's own
uncertainty: the position test then uses the larger of
``position_tolerance`` and ``relative_tolerance`` times the combined
position error and span-scaled proper-motion error (``cenraerr``,
``cendecerr``, ``cenpmraerr``, ``cenpmdecerr``), and the flux test uses the
larger of the absolute limit and ``relative_tolerance`` times
``amp_error``. Bright sources are judged as before. Sources without finite
astrometric errors use the absolute tolerance alone. The option is off by
default and is recorded in ``objects.meta['relative_tolerance']``.

By default each exposure line-searches its own centroid step and limits it
to 0.5 px before the exposures are combined (``step_control='visit'``).
For faint sources this per-exposure decision often rejects the step or
flips between exposures from sweep to sweep, so sources either never move
or never settle. With ``step_control='source'`` each exposure reports its
full Gauss-Newton step, linearized at the best amplitude for the current
position. The combined fit proposes one move per source, limited to
``step_limit_mas`` (default half the median pixel scale) for the position
change plus the time span times the proper-motion change. A move is kept
only if the source's total chi-square over all exposures does not rise. On
the next sweep each exposure measures the chi-square with the source at the
new and at the last accepted track, over the same pixels in the same
residual image, so the comparison is not swayed by the fitting box moving
or by neighbours changing between sweeps. A rejected move is halved, at most three times,
then undone, and that source's step limit is halved; each accepted move
doubles the limit back up. ``position_prior_mas`` adds a Gaussian prior of
that width pulling each source toward its master position (centroid
weighting only). ``min_astrometric_snr`` holds sources whose combined flux
S/N from the first sweep, ``astrom_snr``, is below the threshold at their
master position with no proper motion (``astrom_flag`` 3); only their
fluxes are fitted. All three are off by default.

The measurement columns ``visit_ra`` and ``visit_dec`` keep each visit's
last measured centroid on the sky (``dra`` and ``ddec`` are reset by the
final flux pass). With the sky centroid covariances they are the input to
``prometheus.dcr.fit_dcr``, which measures differential chromatic
refraction: one coefficient per band (mas per magnitude of colour per unit
tan z, along the direction to the zenith) and optionally a translation per
exposure, solved jointly with every star's position and proper motion.
With ``ccds`` (a CCD label per exposure) it also fits a constant colour
slope for each band and CCD, for colour terms fixed to the focal plane
such as lateral colour in the optics; these are relative (their mean over
groups is not constrained). ``fixed_ccd_terms`` instead removes terms
measured elsewhere, for example against Gaia with
``validation/dcr_gaia_residuals.py``, in the same colour.
``prometheus.dcr.refraction_geometry`` gives tan z and the zenith
direction for a site (CTIO by default) and ``prometheus.dcr.dcr_shift``
evaluates the model. See ``DCR_PLAN.md`` for the scheme. Applying the
correction inside ``forced`` is not implemented yet.

``objects.meta['sweep_log']`` has one entry per sweep with the number of
active sources failing the position test only, the flux test only, both,
or with a non-finite chi-square, and (source step control) how many moves
were limited or rejected. The source column ``conv_fail`` gives the last
sweep's failures as bits: 1 position, 2 flux, 4 chi-square.

Frozen source models remain in the exposure residuals. The final flux pass
includes every source. Set ``freeze_converged=False`` to revisit every
source on each sweep.

To allow linear proper motion, use ``fitpm=True`` (the default).

.. code-block:: python

    sources, measurements = forced(files, fitpm=True, minfitpm=3, mindeltat=365.25)

The default motion fit requires at least three distinct observation times
spanning at least 365.25 days for each source. Sources with insufficient
coverage use a single sky position. The astrometric fit weights each visit
by its two-dimensional centroid covariance, propagated through the local
WCS into east and north. Visits with unusable covariance are excluded from
that weighted fit. If none has usable covariance for a source, the fit
uses flux signal-to-noise weights. Set ``astrometry_weighting="snr"`` to
use those weights throughout. The measurement table records the centroid
covariance from the last update in pixel² and mas². ``cenra`` and ``cendec`` are in degrees
at the reference epoch, which is the mean observation time unless
``refepoch`` is set to an Astropy ``Time``. The reference epoch is recorded
in ``sources.meta["refepoch_jd"]``. The ``cenpmra`` and ``cenpmdec`` columns
hold μₐ cos δ and μδ in milliarcseconds per year. Use ``pm_fitted`` to check
which sources had their motion fit.

Astrometric uncertainties are in ``cenraerr`` and ``cendecerr`` (mas, east
and north at the reference epoch) and ``cenpmraerr`` and ``cenpmdecerr``
(mas/yr). With centroid weighting they are formal errors from the visit
covariances; ``astrom_rchisq`` is the reduced χ² of the astrometric fit over
``astrom_ndof`` degrees of freedom, so multiplying the variances by it gives
empirical errors. ``astrom_flag`` is 0 when the source was fitted with the
requested weighting, 1 when it fell back to flux S/N weights because no
visit had a usable covariance, and 2 when nothing usable was left and the
previous position and motion were kept (errors are then NaN).

Formal centroid errors do not include per-exposure WCS errors, which for
Gaia-tied solutions are typically several mas and dominate for bright
stars. Set ``astrometric_floor_mas`` to add a per-visit error in quadrature
to the east and north centroid errors:

.. code-block:: python

    sources, measurements = forced(files, fitpm=True, astrometric_floor_mas=8.,
                                   astrometry_clip=5.)

``astrometry_clip`` rejects visits whose two-dimensional distance from the
fitted track exceeds that many sigma, for example cosmic rays, blends, or
an exposure with a bad WCS. The distances are scaled by their median
relative to a χ² with two degrees of freedom when that exceeds one, so
underestimated covariances do not cause good visits to be rejected.
Rejected visits are re-tested on each iteration and in later sweeps. The
measurement column ``astrom_used`` marks the visits kept, and
``astrom_nclip`` counts those rejected per source. Both options are off by
default.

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

In a synthetic benchmark with 20,000 stars in 20 exposures, freezing reduced
the shared-position fit from 21 min 25 s to 2 min 54 s and the proper-motion
fit from 19 min 27 s to 3 min 06 s. Both runs returned all 400,000
measurements. With proper motion, the median absolute flux error remained
1.17% and the median per-exposure position error remained 1.25 mas.

Temporary storage
-----------------

Forced photometry processes one exposure at a time and subtracts the sky
on its first visit. It keeps residual and inverse-variance planes in RAM up to
a 256 MiB cache budget by default. Exposures that do not fit in the remaining
budget use temporary NumPy files. On each later sweep, the fitter maps those
files and updates the residual in place. Temporary files are removed when
fitting finishes or raises an exception.

Set ``ram_budget_mib`` to change the cache size or to zero to memory-map every
exposure. Set ``scratch_dir`` to an existing directory to choose where the
files are created. Otherwise the system temporary directory is used.

.. code-block:: python

    sources, measurements = forced(
        files, ram_budget_mib=512, scratch_dir="/path/to/scratch"
    )

Two double-precision planes take about 16 bytes per pixel. This budget covers
the cached planes. Working arrays and source catalogs use additional memory.
The output source table metadata reports the number of exposures and plane
bytes in RAM and on disk.

Experimental WCS projections
----------------------------

The fitter uses the full Astropy WCS by default. To compare native
approximations during the update sweeps, set ``projection_mode="affine"``
for a local transform per source and exposure, or
``projection_mode="polynomial"`` for a shared model per detector image.
Both modes evaluate the approximations in C++.

The fitter checks each approximation against the full WCS during setup.
``projection_tolerance_mas`` sets the sampled error threshold and defaults
to 0.1 mas. The affine mode uses the full WCS for points outside the
local half-pixel range or whose affine checks fail. The polynomial mode
uses the full WCS outside the fitted domain or if the detector model
fails validation. Final coordinates use the full WCS in all modes.

Joint detection for the master catalog
--------------------------------------

To find stars that fall below the detection threshold in individual
exposures, use the joint detector with the original FITS files and their
companion catalogs and PSFs.

.. code-block:: python

    from prometheus.forced import forced, joint_master

    master = joint_master(files, threshold=5, samples_per_fwhm=3)
    sources, measurements = forced(files, mastertab=master)

You can also pass ``master_method="joint"`` and
``master_options={"threshold": 5}`` to ``forced``. The catalog-only method
is the default. The joint detector starts with repeat detections in the
companion catalogs and subtracts their recorded models from each visit.
For a master list built entirely from joint peaks, search the original
exposures with their sky backgrounds removed. This mode skips catalog
seeding and stellar-model subtraction.

.. code-block:: python

    master = joint_master(files, use_catalog_seeds=False, threshold=5)

By default, the combined significance map supplies the candidate positions
and scores. Pass ``refine=True`` to ``joint_master`` (or include it in
``master_options``) to refine and verify candidate positions on the original
detector pixels before fitting.

Pass ``measure_shapes=True`` to include the Gaussian-equivalent major and
minor FWHM in arcseconds and the position angle east of grid north in
degrees. These diagnostics use the local curvature of the joint
significance map at the original grid peak. Catalog seeds and peaks
without a valid curvature estimate have undefined shapes.

The public call returns the master catalog. Its joint significance and
visit-coverage planes are temporary search products.

The search samples a common tangent-plane sky grid, with three samples per the narrowest
PSF FWHM by default. It interpolates the PSF-weighted signal and inverse
variance separately from each visit. The output includes ``joint_snr`` and ``detection_filter`` for new candidates.
Catalog seeds have an undefined joint significance.

The algorithm assumes a steady source within a filter and combines each
filter independently. Input fluxes in a given filter should be on a
common scale. If they differ, supply ``flux_scales`` in input order.
Each scale is the expected flux in that image's units for a source of
unit common-scale flux. The default uses one for every image. Candidates
must have usable pixels in at least two visits by default. This detection
pass uses a fixed sky position and can lose sensitivity to motion across
the visit span.

Search planes are temporary memory-mapped files, with one filter processed
at a time. Set ``scratch_dir`` to place them on a particular disk. For a
wide mosaic, pass overlapping fields separately and merge their master
catalogs before fitting.

The map builder fits two splines from the common grid to detector
coordinates and checks them against the exact WCS between samples.
It uses the exact transform for exposures that fail the spline check.
The compiled accumulator interpolates and combines both statistical
planes in one pass. Joint scores use the supplied per-pixel errors
and assume independent detector pixels within each exposure. Correlated
noise can broaden their null distribution.
