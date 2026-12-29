# Differential chromatic refraction (DCR) in Prometheus forced astrometry: proposed scheme

Status (2026-12-26, branch `review-v2.2.6`):
- **Done:** measurement code `prometheus/dcr.py` (`refraction_geometry`, `dcr_shift`, `fit_dcr`), and `forced()` now keeps the per-visit centroids (`visit_ra`, `visit_dec`).
- **Validated on simulations** (`tests/test_dcr.py`):
  - k recovered with calibrated pulls;
  - translations recovered up to the gauge;
  - quadratic term recovered;
  - outliers clipped;
  - end to end through `forced()` on simulated images with injected DCR (k = 50 mas/mag recovered as 50.1 ± 0.2, three seeds);
  - fitting residuals from tracks fitted without DCR biases k low, as expected (§4).
- **Tested on real data without the forced fit** (`validation/dcr_gaia_residuals.py`; results in `validation/dcr_gaia_out/REPORT.md`): 1,773 LMC DECam cutouts measured against Gaia DR3.
  - The colour slope follows the parallactic angle and scales with tan z through the origin.
  - k1 = −44.0 ± 0.5 (g), −9.1 ± 0.2 (r), −2.7 ± 0.2 (i), in mas per mag BP−RP per unit tan z.
  - Also found: constant per-CCD colour terms fixed to the focal plane (g median 10 mas/mag), which the model needs; and k2 = −2.1 ± 0.6 in g.
- **Per-CCD colour terms in `fit_dcr`:** `ccds=` fits one constant colour vector per (band, CCD); the terms are relative. `fixed_ccd_terms=` removes known terms instead.
  - On simulations, leaving the terms out biases k1 by about 10σ (g 51.9 against 50, r 13.4 against 12; rchisq 1.7). Fitting or fixing them recovers k1 with rchisq 0.99.
  - These terms are mostly radial in the focal plane and agree between the two pointing halves. Mapping them in finer detail across the focal plane would be a separate instrument project, for example with NSC DR3.
- **Applied inside `forced()`** (2026-12-29, branch `dcr-forced`): `forced(..., dcr=dict(k1=..., color=..., c0=..., [k2, ccd_terms, ccds, translations, site, hour_angle]))`. Hooks 2–3 of §5: models are placed at the refracted position and the shift is removed before the track fit; per-visit shifts in `dcr_east`/`dcr_north`, helper `dcr.visit_shifts`. Test: injected DCR with no motion, colour slope of the fitted motions 0.81/−0.66 → 0.02/−0.06 mas/yr per mag.
- **Checked on real forced outputs** (LMC brick work3, 100 tiles, r band): k1 = −9.12 (tile scatter 0.49), the same as the Gaia-residual value. Removing it post hoc changes the held-out Gaia pmRA colour slope from −0.71 to −0.23 mas/yr per mag, against −0.40 predicted from the drift of the visits' hour angles over the years.
- **Not done:** colour errors in the visit covariances; colours from Prometheus g−i instead of Gaia.

## 1. Why it matters

The atmosphere moves every source toward the zenith by R(λ)·tan z. Within one broad filter, a blue source's photons sit at shorter wavelengths than a red source's, so the blue source is refracted more. Each exposure's WCS is fitted to reference stars and absorbs the shift for their typical colour. Everything else carries a leftover shift:

  Δ_ij = k_b · (c_i − c_ref,j) · tan z_j   along the direction to the zenith, û_j

Here i is the source, j the exposure, b the band, c a colour (g−i or Gaia BP−RP), z_j the zenith distance and û_j the unit vector toward the zenith. DECam has no atmospheric dispersion corrector.

**Expected size:** blackbody spectra, DECam band edges, CTIO pressure of 780 hPa and 10 °C, script `dcr_est.py` in the shared session-notes folder.

| band | k_b, mas per mag of g−i per unit tan z | spread over the LMC colour range (Δ(g−i) ≈ 1.7) at tan z ≈ 1 |
|---|---|---|
| g | ≈ 50 | ≈ 85 mas |
| r | ≈ 12 | ≈ 20 mas |
| i | ≈ 4 | ≈ 7 mas |

The LMC is never closer than z ≈ 39° from CTIO (tan z ≥ 0.82). DCR is therefore a major term in g, comparable to the 10–20 mas floor in r, and minor in i.

**Effect on proper motions:**
1. **Jitter.** û_j rotates with hour angle, so within a band DCR adds a colour-dependent jitter between exposures. The floor partly absorbs it.
2. **Bias.** If the hour-angle or airmass distribution changes from season to season, the shift drifts with time. That drift is fitted as a colour-dependent proper motion, and no floor removes it. Bright blue main-sequence stars and red giants in the LMC would then show different mean motions.
3. **Mixed bands.** Fitting g, r and i in one track gives each band a different offset for the same star. Uneven band coverage in time then also produces false proper motion.

## 2. Model (global, not per star)

For exposure j in band b, apply a shift to the predicted position of every source before projecting it into the image:

  Δ_ij = [k_b,1 · (c_i − c0) + k_b,2 · (c_i − c0)²] · tan z_j · û_j  +  t_j

- **k_b,1 and k_b,2:** global coefficients per band. They are fitted once from the data and not per star. The quadratic term is optional; start with the linear term only.
- **c_i:** colour per source; see §3.
- **c0:** one fixed reference colour, for example the median colour of the Gaia stars in the field.
- **t_j:** an optional per-exposure translation in east and north. It absorbs the difference between c0 and the colour mix of that exposure's WCS reference stars, i.e. the part of the refraction the WCS already took out. Without t_j that difference becomes a shift common to all stars in the exposure. This translation is effectively a per-exposure WCS re-registration to Gaia, which is worth having anyway: it is what the floor currently approximates.

This adds 1–2 parameters per band, and 2 per exposure if t_j is used. Nothing is added per star, so it cannot alias with each star's proper motion.

## 3. Inputs

**Zenith distance and parallactic angle per exposure:**
- Use the header ZD (or AIRMASS) and HA if they are present. DECam raw headers have them, but this needs checking on the user's cutouts.
- Otherwise compute them from DATE-OBS, the exposure-centre RA/Dec and the CTIO site (latitude −30.1690°, longitude −70.8063°, 2207 m).
- Parallactic angle: q = atan2(sin H, tan φ cos δ − sin δ cos H), with û = (sin q, cos q) in (east, north).
- Use astropy with IERS auto-download off. Sub-arcminute accuracy is plenty.
- z and q vary across a 2.2° DECam field by ~1°. That is negligible for the shift, so use one value per exposure, or evaluate it per source cheaply.

**Colour per source, in order of preference:**
1. Gaia BP−RP for matched stars. This is independent and available from the start.
2. Prometheus g−i from forced runs in the other bands. Colours from a first pass are good enough, since the shift is only weakly sensitive to colour errors: a 0.1 mag error gives 5 mas in g at tan z = 1.
3. No colour: use c = c0, so no correction, and set a flag.

**Colour transformation:** k_b fitted against BP−RP is not the same as k_b against g−i. Fit k_b in the same colour that will be applied, or fit a linear BP−RP to g−i relation in the field.

## 4. Calibration of k_b

Fit k_b from the data rather than adopting the blackbody numbers, which serve only as a sanity check.

1. **Data:** take per-visit astrometric residuals from a converged forced run without DCR. Use only well-measured stars: astrom_flag 0, astrom_snr > 50, no neighbour within 3″, and a colour available. The residual is the visit position minus the fitted track at that epoch, in east and north (mas).
2. **Project** each residual onto û_j (the parallel component) and onto the perpendicular direction. The perpendicular component should be flat with colour: it is the null test.
3. **Weighted least squares:** r∥_ij = k_b · (c_i − c0) · tan z_j + t_j·û_j + noise, with weights from each visit's covariance plus the floor. Clip at 5σ.
4. **Iterate:** with k_b fixed, refit the tracks, recompute the residuals and refit k_b. Once or twice is enough, because the problem is linear and the coupling is weak.

**Caveat: tracks absorb part of the DCR.** Each track (position and proper motion) is fitted per star, so it can absorb a constant-in-time DCR offset and part of a linear drift in time. The residuals then show only the part of DCR that varies between exposures. That part is exactly what constrains k_b, because tan z_j and û_j change from exposure to exposure. To avoid any bias, fit k_b jointly with the tracks: stack all stars' visits into one sparse least-squares problem with per-star track parameters and global k_b, solved by eliminating the per-star blocks (Schur complement). Do this only if the iterative estimate turns out to be unstable.

**Expected precision:** thousands of bright stars × 40+ visits should pin k_r to well under 1 mas/mag, and k_g better still because the signal is larger.

## 5. Where it goes in the code

**New option:** `forced(..., dcr=None)`, where `dcr` is a dict containing:
- `coeffs` = {band: (k1, k2)};
- `color` = an array matched to the master catalog, NaN where unknown;
- `c0`;
- `site`, defaulting to CTIO;
- `translations` = optional per-exposure (t_e, t_n).

**Hooks:**
1. `getimageinfo` records the band, tan z_j and û_j for each exposure: from header keywords, or computed.
2. `compute_image_coordinates` adds Δ_ij to the projected sky position, so the model PSF is placed at the refracted position. Without this the centroid steps fight the correction every sweep.
3. `update_object` subtracts Δ_ij from the per-visit offsets before the track fit, so the fitted track is the true, refraction-free track.

**Error propagation:** add (k_b · σ_c · tan z_j)² along û_j to each visit's covariance when σ_c, the colour error, is known.

**Output:** per-source `dcr_color` and `dcr_applied`; `objects.meta['dcr']` with the coefficients; a per-visit column of the applied shift.

**Calibration helper:** a separate function, `fit_dcr(objects, measurements, iminfo, color, ...)`, returning k_b with errors and the diagnostic arrays. It is not part of the forced sweeps.

## 6. Validation plan

1. **Detection, possible now with no code changes:** use the existing r-band 40-cutout run and Gaia BP−RP. Plot r∥ against (c − c0) · tan z, and r⊥ as the null test. Expect a slope of roughly 10 mas per mag.
2. **Simulation:** inject DCR with known k_b into the mock exposures (`make_mock_exposures` with colours and per-exposure tan z and û). Check that `fit_dcr` recovers k_b and that forced with `dcr` removes the colour-dependent proper-motion bias. This becomes a regression test.
3. **LMC, per band:** fit k_g, k_r and k_i separately. They should scale roughly 4 : 1 : 0.3, as in §1.
4. **Proper-motion checks against the Gaia hold-out, before and after:**
   - the proper-motion residual against colour should go flat;
   - the median proper-motion difference between blue main-sequence stars and red giants should shrink to the level expected from real kinematic differences;
   - g-only, r-only and i-only proper motions should agree.
5. **Paper:** quote k_b, its uncertainty and the size of the proper-motion change it causes.

## 7. Order of work

1. Run the r-band diagnostic (§6.1) on the existing outputs. If the slope is consistent with zero at the 2 mas/mag level, DCR can wait for the g-band data.
2. Write `fit_dcr` and the simulation test (§6.2).
3. Add the `dcr` option to forced, with the hooks in §5.
4. Do the per-exposure translation t_j as part of item 3, or as its own option (`register_to_gaia`). It is useful even without DCR.
