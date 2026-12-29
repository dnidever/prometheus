# Prometheus v2.2.6 review

Reviewed: `origin/main` at `d318faa` (v2.2.6). Branch: `review-v2.2.6`, with two commits:

- `38f84cc`: crash and forced-photometry fixes, plus astrometric uncertainties
- `d7735ff`: inverse-variance weighting in the least-squares steps. This commit is separate so it can be dropped if you want to keep the v1.5.1 behaviour.

Line numbers refer to `d318faa`. New regression tests are in `tests/test_review_regressions.py`. All of them fail or hang on `d318faa` and pass on the branch. The full suite passes: 246 tests, built in place with `python setup.py build_ext --inplace` (see the testing note at the end).

**Paper impact.** Every finding marked *fixed* below is also in tag `v1.5.1`, which the paper describes; I checked each one with `git show v1.5.1:…`. Only eight commits separate v1.5.1 from main.
- The paper's forced-photometry simulations used model-based error planes and no masked pixels. They were therefore affected only by finding 3 (the 1/σ⁴ weighting), and only mildly, because those runs were sky-dominated.
- The real-data DECam LMC run is affected by findings 1 to 6.

Severity scale:
- **critical**: crashes or wrong science output in normal use
- **high**: biased or mis-calibrated results
- **medium**: robustness problems, or results that depend on configuration
- **low**: cosmetic, dead code

---

## A. Fixed on the branch

### 1. Active debugger calls stop batch runs. Critical, fixed.
- `leastsquares.py:44` `inverse()`: `np.linalg.inv` fails on an exactly singular Hessian and the code drops into `pdb`. This happens with duplicate or coincident sources, a star whose fit pixels are all masked, or zero-flux sources in `jac_covariance`. Under Slurm, stdin is closed, so the job either dies or hangs.
  - Fix: catch `LinAlgError`, emit a `RuntimeWarning` and use `np.linalg.pinv`.
- Other active stops, now replaced by proper exceptions:
  - `ccddata.py:586`: a slice that selects no pixels now raises `IndexError`.
  - `getpsf.py:630`: a non-finite PSF FWHM during the PSF fit now raises `ValueError`.
  - `groupfit.py:556`: a mismatch between the number of free parameters and `args` now raises `ValueError`. This one was not in the original list.
- Tests: `test_inverse_of_singular_matrix_warns_instead_of_debugger` (hangs on main), `test_ccddata_empty_slice_raises`.

### 2. `projection_mode='affine'` crashes once sources freeze. Critical, fixed.
- Code: `forced.py:980`, `_forced_wcs.py:72-80`.
- Cause: `AffineProjection` stores one linearization per source, built from the anchors of all of an exposure's rows at sweep 0. With `freeze_converged=True`, later sweeps pass only the unfrozen rows. `project_forced_coordinates` then gets N_active points and N_all coefficient rows, and fails with `ValueError: expected eight affine coefficients per point`. If the lengths had matched, every source would have been projected with another source's linearization.
- Fix:
  - New `ExposureProjection.select(rows)`. It returns `self` for detector-wide projections and a row-sliced copy for affine ones.
  - `forced()` passes the `selected` mask to `_fit_exposure`, which slices the projection before using it.
  - A projection is only ever built from the full row set.
- Test: `test_affine_projection_survives_frozen_sources`. With one source kept active, affine positions agree with exact-WCS positions to 1e-7 deg and fluxes to 0.1%.

### 3. Python least-squares steps weight pixels by 1/σ⁴. High, fixed in a separate commit.
- Code: `leastsquares.py:298` (QR), and the same pattern in the SVD, Cholesky, LU, sparse and KKT solvers.
- Cause:
  - Every caller of `jac_solve` passes `wt = 1/σ²`: `getpsf.py:1100`, `groupfit.py:892`, `models.py:3130`, `forced.py:420`, `multifit.py:205`.
  - The solvers use that value as a row scale, so each step solves `JᵀW²J δ = JᵀW²r`.
  - `jac_covariance` and the line searches use the correct `JᵀWJ`, so the estimator and its reported covariance disagree.
  - The native forced centroid step (`models.cpp:2867-2879`) deliberately reproduced the same behaviour.
  - The native sequential `allfit` solver was already correct.
- Monte Carlo on a Gaussian star with data-derived Poisson errors, which is what `CCDData.error` gives when no error plane is supplied (4000 trials each):

  | flux | bias, main | bias, fixed | scatter, main | reported error | scatter, fixed |
  |---:|---:|---:|---:|---:|---:|
  | 500 | −11.7% | −5.4% | 13.2% | 13.0% | 13.0% |
  | 20,000 | −0.91% | −0.21% | 0.99% | 0.81% | 0.80% |
  | 200,000 | −0.43% | −0.04% | 0.46% | 0.23% | 0.23% |

  For bright stars the scatter on main is 2× the optimum, while the reported errors match the optimal estimator. The errors are therefore under-estimated by about 2×.
- Fix: `jac_solve` now documents `weight` as inverse variance and row-scales by `sqrt(weight)`. The C++ forced step uses `JᵀWJ`. The low-level `*_jac_solve` functions keep row-scale semantics, so the existing tests are unchanged.
- Test: `test_jac_solve_uses_inverse_variance_weights`, parametrized over 4 solvers.
- The −5% bias that remains at flux 500 comes from finding 8, not from this one.

### 4. Forced photometry ignores the bad-pixel mask, and the final flux pass is unweighted. High, fixed.
- `forced.py:936`: `_ExposureStore.open` invalidates only non-finite data and errors. `image.mask` (saturation, bad columns, cosmic rays) is never used.
- `models.cpp:3092`, and the Python fallback at `forced.py:409`: the fixed-position amplitude used in the final flux pass is **unweighted** (`dot/norm2`, or `nnls` without weights). Pixels that `CCDData` or the store zeroed because they were bad still enter that fit with full weight.
- Measured on a mock: a 3×3 dead patch beside a star's core cut its forced flux by **32%** on main (14955 vs 22108). Real DECam data have bad columns, saturation bleeds and CCD edges, so this applies to the LMC run.
- Fix:
  - The mask is honoured.
  - The fixed-position amplitude is inverse-variance weighted, in both C++ and Python.
  - The chi-square degrees of freedom and `npix` count only weighted pixels.
  - A source with no weighted pixels now gets `npix=0`. Before, it sent the whole exposure to the Python fallback.
- Test: `test_forced_flux_ignores_dead_pixels`.

### 5. Forced weights depend on image units through the σ ≥ 1 floor. Medium-high, fixed.
- Code: `forced.py:940`, `:504`, `:353`.
- Cause: `weights = 1/max(σ, 1)²`. For images where σ < 1 (calibrated units, nanomaggies, e⁻/s), every pixel gets weight 1: the fits become unweighted and the covariances are wrong.
- Measured: rescaling the mock images by 1e-3 moved the fitted positions by up to 1.7 mas on main.
- Fix: no floor. Zero weight for σ ≤ 0 or non-finite σ.
- Test: `test_forced_is_invariant_to_image_units`. Positions agree to 1e-8 deg, and fluxes and errors scale exactly.

### 6. No position or proper-motion uncertainties. High (methods), fixed.
- Code: `forced.py:645` `update_object`.
- Problem: the code fits the reference-epoch position and the proper motion, but never reports their uncertainties. Gaia pulls and the paper's error-calibration statement ("Measurements … uncertainty calibration") cannot be checked without them.
- Fix: new columns `cenraerr`, `cendecerr` (mas, east/north at `refepoch`), `cenpmraerr`, `cenpmdecerr` (mas/yr), `astrom_rchisq` and `astrom_ndof`.
  - **Centroid weighting:** the errors are the formal GLS errors from the per-visit covariances. Multiply the variances by `astrom_rchisq` to get empirical errors. This matters because of finding 9.
  - **S/N weighting:** the weights are only relative, so the covariance is scaled by the per-axis residual scatter.
- Test: `test_proper_motion_uncertainties_are_calibrated`, for both weightings. Pull standard deviation is within 0.12 of 1 over 300 trials.
- Not reported yet: the position–PM correlation, which is non-zero when a source's epochs are asymmetric about `refepoch`. Add it if it is needed for the Gaia comparison.

### 7. `average_photometry` averages inverse flux. High, fixed.
- Code: `forced.py:882`.
- Cause: the code averages `2.5118864**mag = 10^(+0.4 m)` weighted by 1/σ_m², then takes `+2.5 log10`. That is a weighted harmonic mean of the fluxes, biased toward faint epochs. In the test case it was 0.13 mag off.
- Fix: inverse-variance mean of `f = 10^(-0.4 m)` with σ_f = f σ_m / 1.0857, using `np.add.at`.
- Test: `test_average_photometry_is_flux_weighted_mean`.

### 7b. Small fixes, low severity.
- `sky.py:73`: `photutilsky` used `MedianBackground` before importing it, so it always raised `NameError`.
- `leastsquares.py:430`: `kkt_jac_solve` returned the tuple from `nnls` instead of the solution.
- `lsq_solve(verbose=True)`: `NameError` on `ount`.

---

## B. Open findings, not changed on the branch

### 8. Errors derived from the data bias faint fluxes low. High (methods).
- Code: `ccddata.py:602`.
- Cause: when no error plane is supplied, `CCDData.error = poissonnoise(data)`. Pixels that fluctuate low get high weight, which biases fluxes low: −5.4% at peak S/N ≈ 8 even with the fix in finding 3.
- Proposed fix: compute the variance from the model (sky + current model)/gain + rn², iterated with the fit, as DAOPHOT does.
- For the LMC run: check that the DECam CP weight maps are read as the error plane. They are sky-based, and then this finding does not apply.

### 9. The native forced centroid covariance is formal, while `amp_error` is χ²-scaled. Medium.
- Code: `models.cpp:2931` vs `:3110`.
- The centroid covariance that feeds the GLS is `(JᵀWJ)⁻¹`, with no reduced-χ² factor. The amplitude error is scaled by χ²/dof.
- In crowded fields, neighbour residuals and PSF mismatch push χ²/dof above 1, so the astrometric weights are over-confident by roughly that factor. This is uniform for similar stars and so harmless to the point estimates, but it affects the errors and the S/N-vs-centroid comparison in the paper.
- Proposed fix: report `astrom_rchisq` (done) and either scale or document.
- Also needed: a per-exposure astrometric floor added in quadrature for WCS residuals. A Gaia-tied DECam solution has about 5–15 mas residuals per exposure, which is much larger than the formal centroid errors of bright stars. Without the floor, bright stars dominate and their PM errors are far too small. Add a `astrometric_floor_mas` option, or fit a per-exposure jitter.
- **Update:** the floor is implemented on the branch as `forced(..., astrometric_floor_mas=…)`, off by default. It adds floor² to the east and north variances of every visit in the covariance-weighted fit. The S/N fallback ignores it, because those weights are only relative. Test: `test_astrometric_floor_calibrates_errors_with_wcs_jitter`, with 1 mas centroid errors and 8 mas jitter. Without the floor the proper-motion pull standard deviation is above 5; with the floor it is within 0.12 of 1.

### 10. No outlier rejection in the astrometric fit. Medium (robustness). Implemented as an option.
- Code: `forced.py:678-712` (on main).
- One visit with a cosmic ray, blend or bad WCS moves the fitted position and proper motion freely. With ~520 exposures this is certain to happen.
- Implemented: `forced(..., astrometry_clip=k)`, off by default.
  - Visits more than k sigma from the fitted track are rejected. The distance is the 2-D Mahalanobis distance for covariance weighting, and the per-axis robust scatter for S/N weighting.
  - Up to 5 rounds; rejected visits are re-tested each round, and clipping stops if fewer than 3 visits would remain.
  - The distances are divided by their median relative to a χ² with 2 degrees of freedom when that is greater than 1, so underestimated covariances do not clip good visits.
  - New measurement column `astrom_used` and source column `astrom_nclip` record the result.
- Tests: `test_astrometry_clip_rejects_single_bad_visit` (both weightings) and `test_astrometry_clip_keeps_clean_visits_with_underestimated_covariance`.
- Caveat: a visit near the threshold can switch between kept and rejected from one sweep to the next and delay convergence. The freezing logic limits this, but watch the convergence counts on real data.

### 11. Forced fluxes are clipped at zero. Medium (methods).
- Code: `models.cpp:3098`, `forced.py:409`/`:433`.
- Forced amplitudes are constrained to be ≥ 0. Then `update_object` drops `amp ≤ 0`, and `make_magnitudes` and `average_photometry` drop non-positive fluxes.
- For forced photometry of faint or variable sources, the per-epoch fluxes are therefore positively biased and the mean flux is biased high near the limit.
- Proposed fix: allow negative amplitudes in the final flux pass, and average in flux before converting to magnitudes.

### 12. The S/N astrometric weights ignore seeing. Low-medium.
- Code: `forced.py:673`.
- Centroid variance scales roughly as FWHM²/S/N², but the weights use S/N² only. This is the fallback path; centroid weighting is the default. The paper's mixed-seeing comparison of S/N and centroid weighting is partly a comparison against this weaker baseline.
- Proposed fix: weight by S/N²/FWHM², with FWHM from `info['fitradius']`.

### 13. The convergence tolerances are absolute, so faint crowded sources never converge. Medium; option added.
- **Update 2026-12-25 (LMC test):** in the 40-cutout LMC bar run about 16% of 20,395 sources hit maxiter=50 unconverged, with or without clipping: 9% at r=16, 22% at r=22; 45% with a neighbour within 1.5" against 15% beyond 3".
- Cause: the position test is a fixed 1 mas (plus span × ΔPM) and the flux test fails a source if any one visit changes by more than 0.1% of max(amp, amp_error, 1), regardless of the source's uncertainty. Faint crowded sources (σ ≈ 30 mas) jitter by a few mas per sweep as neighbours are refitted and never pass.
- Fix on the branch: new `forced(relative_tolerance=None)` option. When set (e.g. 0.1), the position limit is max(position_tolerance, f·σ), with σ the hypot of the position error and span × the PM error, and the flux limit per visit is max(absolute limit, f·amp_error). Off by default; recorded in `objects.meta`. Regression tests cover early convergence, missing errors and unchanged default behaviour.
- Not yet tried on the LMC data.

Original note:
- Code: `forced.py:1119`, `:1162`.
- `span` is the largest |t − refepoch| over all exposures, not over each source's own epochs. This is conservative, so it is fine.
- Not a bug, but it matters for the paper text: frozen sources are not re-centred when their neighbours change later. The final pass refits only fluxes. The paper's description at line 376 is accurate.

### 13b. Per-exposure step acceptance; sources wander from their detections. Medium; options added, limit cycles open.
- **LMC test (2026-12-26):** about 10% of sources end ≥0.5″ from their master positions and 1% end 1.5–2″ away. 557 near-non-detections never move (every visit has dra=ddec=0) and carry PM errors above 50 mas/yr.
- **Cause, first part:** each exposure line-searches and clamps its own centroid step to 0.5 px before the steps are combined. For low-S/N visits the line search often returns 0, and which visits accept can flip from sweep to sweep. That is a plausible cause of the limit cycles.
- **Cause, second part:** nothing ties a source to its master position.
- **Fix on the branch, all options off by default:**
  - `step_control='source'`: a raw Gauss-Newton step per exposure from new C++ kernels `forced_recenter_raw_f32/f64`, linearized at the fixed-position amplitude. The combined move is limited to `step_limit_mas`, and acceptance is decided on the source's total χ² on the next sweep, with halving and backtracking.
  - `position_prior_mas`.
  - `min_astrometric_snr`, which holds and flags low-S/N sources (`astrom_flag` 3, column `astrom_snr`).
  - Logging: per-sweep `objects.meta['sweep_log']` and per-source `conv_fail`.
- **Stress test** (`validation/forced_step_control_stress.py`: 12 epochs; bright stars with faint companions 1.2–2 px away; isolated faint sources; 3 seeds):

  | case | unconverged, visit → source | worst isolated faint drift, visit → source | bright median, visit → source | companion median, visit → source |
  |---|---|---|---|---|
  | perfect PSF | 0.44 → 0.02 | 366 → 282 mas | 1.6 → 2.3 mas | 301 → 189 mas |
  | 3% PSF mismatch | 0.69 → 0.07 | 1,828 → 251 mas | 1.7 → 12.5 mas | 391 → 149 mas |
  | 3% mismatch, brighter companions | 0.83 → 0.07 | 1,763 → 487 mas | 17.3 → 7.8 mas | — |

- **Caveat, bright stars:** with PSF mismatch and an undetectable companion, source step control follows the falling χ² to a minimum where the companion takes up mismatch light and the bright star shifts by about 10 mas. Visit step control avoided that only because the companion wandered off.
- **Prior and hold:** the 30 mas prior barely helps there, because the companions' formal errors are small. `min_astrometric_snr=5` halves the companion drift (149 → 85 mas). Many of these companions reach S/N 5–30 by soaking up mismatch light.
- **Verdict on mocks (before the fix below):** source step control fixed convergence and isolated-source drift. Faint companions of bright stars still need a better PSF, or a test for unresolved companions. The LMC rerun below shows that much of this gain came from the acceptance bug.
- **LMC test (2026-12-26, B = source):** unconverged sources fell from 13.6% to 0.2%, but faint proper motions stayed near their starting 0.0 (median cenpmra r 21–22: 1.96 visit vs 0.01 source; Gaia G 20–21 dPMra −0.17 vs −1.24).
- **Cause (fixed):** acceptance compared a source's χ² total with the total from an earlier sweep. Two things change between sweeps besides the source's own step:
  - its fitting box, which follows the trial position, swaps whole pixel rows in and out (χ² jumps of about 20–50 for a box of about 320 pixels);
  - neighbours move and change their fluxes.

  For faint sources both are larger than the real improvement, so their steps were rejected and they stalled near the start. On isolated mocks at combined S/N about 50 with an injected 40 mas/yr motion, the mean motion came out at 0.7 of the truth, and the pulls had SD 0.72.
- **Fix:** the raw kernels now also return each visit's χ² at the trial track and at the last accepted track, over one box centred on the accepted position in the same residual image (`reference_x`/`reference_y`, columns 9 and 10). `_SourceSteps.review` compares those paired totals.
  - Same mocks: source and visit motions agree to within 0.1σ on average, against −0.5 to −0.7σ before.
  - Median sweeps went from 16–21 to 6–10.
  - Tests: `test_raw_kernel_pairs_trial_and_reference_chisq_on_one_box` and `test_forced_source_steps_recover_low_snr_proper_motion`, which fails under the old rule.
  - The stress table above predates this fix and was not rerun.
- **LMC rerun on 08d3a58 (2026-12-26).** Same 40 r cutouts; floor 20, clip 5, relative_tolerance 0.1. Runs: A2 visit, B2 source, C2 source + min_astrometric_snr 5, D2 C2 + prior 280 mas.
  - Faint PM medians now match visit mode in every magnitude bin; the shrinkage is gone.
  - Unconverged: 13.6 / 12.9 / 12.8 / 12.9%. Among unconverged sources, conv_fail is the same in every run: position only 0.07, flux only 0.16, both 0.77. `steps_rejected` is about 0 throughout.
  - Gaia hold-out results agree across all four runs to 0.02 mas/yr in every G bin. Pull MAD is 0.65–0.91 at G < 20 and 1.15–1.18 at G 20–21.
  - Bright stars (r < 19) are unchanged between B2 and A2: p90 difference 0.0 mas.
  - The offset from the master position overstates wandering. The master positions themselves sit 76 / 318 / 478 mas (median / p90 / p99) from Gaia, and the fitted positions sit closer: 39 / 156 / about 925 mas. Genuine wanderers, more than 300 mas from Gaia, make up about 3.3% in every run.
- **Verdict:** source step control is safe but changes little on real data. The 13% limit cycles remain open; most fail the position and flux tests together. That points to coupling between neighbours, not to the per-source step rule. The production run uses the D2 settings.

### 14. `update_object` Cholesky raises on degenerate covariances. Critical, fixed.
- Code: `forced.py:631`, `:698`.
- This crashed the real LMC forced run after 74 min: `numpy.linalg.LinAlgError: Matrix is not positive definite` from `forced.py:698`. It used 40 DECam r-band cutouts with polynomial projection, `fitpm=True` and centroid weighting.
- Cause: `_valid_covariance` accepted any matrix with `xx*yy > xy²`. That test passes for matrices that are singular to double precision, for example xx=2.4986, xy=7.7553, yy=24.071, correlation 1.0, which `cholesky` rejects. It also passes when `xx*yy` overflows to inf.
  - One such visit made the whole run fail.
  - Likely sources are edge or masked stars and very faint stars with nearly degenerate centroid directions.
- Fix:
  - `_valid_covariance` now requires finite entries, positive variances and |correlation| < 1 − 1e-8. The test is scale free and cannot overflow. Visits that fail it are dropped from the GLS.
  - The GLS and S/N fits are now helpers (`_gls_astrometry`, `_snr_astrometry`) that return None instead of raising on `LinAlgError` or a non-finite solution.
  - The order per source is: GLS on the usable covariances, then flux S/N weights, then no update.
  - New `astrom_flag` column: 0 = fitted with the requested weighting, 1 = S/N fallback, 2 = not updated.
  - When the flag is 2, the previous position and motion are kept, `pm_fitted=False`, and the error columns, `astrom_rchisq` and `astrom_ndof` are NaN or 0. In every case the reported errors come from the estimator that was actually used.
- Tests: `test_update_object_survives_degenerate_visit_covariance` (unit-correlation, overflow, zero and NaN covariances) and `test_update_object_falls_back_to_snr_then_keeps_position`. The unit-correlation matrix raises `LinAlgError` with the old check.

### 15. Coadd inverse-variance weights depend on the resampling phase. Medium (methods).
- Code: `coadd.py:626`.
- The `ivar` weight is `1/noise`, where `noise = Σ f² var` is the variance after interpolation. Σf² ranges from 0.25 (half-pixel phase) to 1 (on the grid) for bilinear resampling, so the same input pixel gets up to 4× more weight depending on sub-pixel phase. The result is a moiré pattern in the effective exposure weights, and a coadd that is not the optimal combination.
- The propagated variance plane is fine. Only the weights are affected.
- Proposed fix: weight by the interpolated *input* inverse variance, Σ f·(1/var) / Σ f, which is what SWarp does, and keep the current propagation for the output variance.
- The paper's coadd text at line 393 is accurate as written. It does not mention this effect.

### 16. `multifit.starfit` cannot run. Low.
- Code: `multifit.py:166`, `:94`, `:193`, `:160`.
- Problems:
  - `meta` is undefined (`NameError` on the first exposure).
  - `count` is undefined.
  - `applytrans` uses `trans[1,0]` for the `[0,1]` term.
  - It transforms the global `jac[:,0:2]` instead of `jac1`.
  - The amplitude column is `i` instead of `4+i`.
- It is exported in `__all__` but used nowhere. Delete it, or mark it experimental. `forced.py` is the real multi-epoch path.

### 17. Python group-fit centroid fallback is unweighted. Low.
- Code: `groupfit.py:693`.
- `cholesky_jac_solve(derivatives, residual)` is called without weights, unlike the C++ path. It is only used when `groupfit_cpp.assemble` is unavailable.

### 18. `jac_covariance` divides by `npix − npars` without a guard. Low.
- Code: `leastsquares.py:585`.
- With `npix ≤ npars`, which happens for stars at the edge with tiny footprints, the covariance becomes negative or infinite without any warning. Guard it and return NaN.
- Related: `jac_solve` computes the zero-column detection and then overrides it with `badpars = []` (line 252). That is dead code, and degenerate columns rely on the `inverse()` hack.

### 19. WCS approximations. Low.
- Code: `_forced_wcs.py:20-27`.
- The "sky" plane is (ΔRA·cos δ₀, Δδ) about the exposure centre, not a gnomonic projection. The approximations are validated against the exact WCS within `projection_tolerance_mas`, so this is safe, but the tolerance is measured in that plane. For a 2.2° DECam field at δ = −69°, the cos δ/cos δ₀ distortion is about 4%, which is negligible at 0.1 mas.
- `ra` wraps correctly. The code would misbehave within a few degrees of a pole, where ΔRA·cos δ₀ is a poor coordinate.
- Proposed fix: document this, or use `SkyCoord.spherical_offsets_to`.

---

## C. Paper and documentation vs code
- §Forced ("generalized least squares … position at a reference epoch and the linear motion") matches the code. The paper does not say that PM errors were not reported in v1.5.1. If the Gaia validation goes into the paper, cite the new columns and state whether the errors are formal or χ²-scaled.
- §Fitting ("parameter increments are derived from the weighted Jacobian … covariance … from the weighted Jacobian"): true only after finding 3 is fixed. Before the fix, the increments used 1/σ⁴.
- The forced default fit radius is 0.5×FWHM (`forced.py:988`), while `solveone`'s own default is 1×FWHM. The paper's ALLFRAME comparison matched radii explicitly, so it is fine. The 0.5×FWHM default is worth stating in the docs.
- Parallax is not modelled. That is fine for the LMC, but Gaia foreground stars in the comparison will show parallax residuals; exclude them by Gaia parallax/S/N.

## Testing note
- Base anaconda has your main clone installed editable. To avoid repointing it, the review worktree was built in place (`python setup.py build_ext --inplace`) and tested with `python -m pytest tests` from the worktree root. Running `pip install -e .` there instead would also work, but it would repoint the `prometheus` import away from your main clone.
- To confirm the tests fail without the fixes, I built an untouched `origin/main` worktree in the scratchpad and ran the new tests against it.
