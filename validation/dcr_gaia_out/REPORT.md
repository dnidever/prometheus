# DCR on real DECam exposures, measured against Gaia (no forced fit)

Script: `validation/dcr_gaia_residuals.py`. Run 2026-12-26 on Tempest (Slurm 1780954, about 12 CPU-minutes).

**Data.** All 1,773 LMC CCD cutouts in `lmcpm/work/wcs`: 483 exposures, 118 g, 230 r and 135 i.
- WCS: CP TPV plus a per-cutout affine refit to the Gaia reference half.
- Catalogs: single-exposure PSF-fit catalogs.
- Gaia DR3 stars: RUWE < 1.4, G < 20.5, isolated within 2″, propagated to each exposure's epoch.

**Method.**
1. For each cutout, regress catalog − Gaia (east, north) on BP−RP. A constant, a linear x/y term and a G-magnitude term are absorbed, with a 20 mas error floor and 4σ clipping. This gives one colour slope s (mas per mag of BP−RP) per cutout.
2. The model predicts s = k1 tan z û + C_ccd: k1 is the refraction coefficient, û points to the zenith, and C_ccd is a constant colour vector per CCD.
3. The script tests the direction and size of s, and fits k1, plus k2 from a colour² term.

## Results

| band | k1, slopes only | k1, with per-CCD terms | held-out Gaia half | blackbody | k2 (per mag², with CCD terms) | χ²/dof, slopes only → with CCD terms |
|---|---|---|---|---|---|---|
| g | −44.0 ± 0.7 | **−44.0 ± 0.5** | −45.6 ± 0.5 | −56 | −2.1 ± 0.6 | 10.1 → 1.5 |
| r | −7.2 ± 0.2 | **−9.1 ± 0.2** | −9.3 ± 0.2 | −13 | −0.4 ± 0.2 | 2.7 → 0.9 |
| i | −1.2 ± 0.2 | **−2.7 ± 0.2** | −2.7 ± 0.3 | −4.4 | −0.5 ± 0.3 | 1.7 → 0.8 |

Units: mas per mag of BP−RP per unit tan z. The sign is negative because red stars refract less, so they sit away from the zenith.

**Direction.** The colour slope follows the parallactic angle.
- g: 114 of 118 exposures have |s| > 5σ, and they track the parallactic angle over 175°.
- r: 66 such exposures, over 178°.
- i: the signal is too small to give a direction per exposure.
- The median 11° offset in g, and a constant perpendicular component, both disappear once the per-CCD terms are included.

**Scaling with tan z.** With a free intercept the intercept is consistent with 0: g 2.0 ± 3.4, r 1.7 ± 1.1 mas/mag. Only tan z 0.81–1.63 is covered, because the LMC never rises higher from Cerro Tololo.

**Band ratios.** g : r : i = 1 : 0.21 : 0.061, against 1 : 0.23 : 0.078 from the blackbody estimate. The absolute size is about 0.7–0.8 of the blackbody value. That estimate is rough: top-hat passbands, blackbody spectra and an assumed 780 hPa pressure.

**Per-CCD colour terms.** They are fixed to the focal plane, which points to lateral colour in the optics; the mount is equatorial, so the focal plane keeps its sky orientation.
- Size: g median |C| 10 mas/mag, up to 15–30 (N1/S1 about −12 to −15 east); r and i about 3 mas/mag.
- They are not atmospheric, and in r and i they bias k1 when left out.
- They stay constant in time but differ from CCD to CCD. A dithered star therefore picks up a different colour offset on each CCD, and its mean position won't absorb it.

**Geometry.** The tan z computed from the exposure time agrees with the header AIRMASS: median +0.007; 5–95% range −0.027 to +0.039.

## What this means for the forced model

- The model holds: the direction follows the parallactic angle, the size scales with tan z through the origin, and the ordering by band is right. All the needed parameters can be measured from single exposures against Gaia:
  - k1 to about 1% in g, 2% in r and 9% in i;
  - k2 in g at about 4σ.
- The size of the effect over a 1 mag colour range, at tan z 0.8–1.6, is about 35–70 mas in g, 7–15 mas in r and 2–4 mas in i. That matters in g and r compared with the 20 mas floor and the PM goals.
- Add to the model:
  - a per-CCD (per-band) constant colour vector;
  - optionally a quadratic colour term in g.
- `fit_dcr` currently has neither. These Gaia-based k1 values and CCD terms can instead be fixed in a DCR correction.
