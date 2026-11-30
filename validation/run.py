"""End-to-end synthetic photometry validation with injected truth."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from astropy.table import Table

from prometheus import allfit, getpsf, models
from prometheus.ccddata import CCDData
from prometheus.prometheus import run


@dataclass(frozen=True)
class Case:
    name: str
    profile: str
    shape: tuple
    options: dict
    min_recovery: float
    max_flux_error_pct: float
    max_centroid_rms_px: float
    asymmetric: bool = False
    expect_binned: bool | None = None
    expect_lookup: bool | None = None
    expected_profile: str | None = None
    core_feature: bool = False


CASES = (
    Case("narrow-gaussian", "gaussian", (.65, .68, .13),
         {"binned": "auto", "psfname": "auto", "lookup": "auto"},
         .70, 3.0, .12, expect_binned=True, expect_lookup=False, expected_profile="PSFGaussian"),
    Case("broad-moffat", "moffat", (2.9, 2.7, .25, 2.4),
         {"binned": "auto", "psfname": "auto", "lookup": "auto"},
         .35, 6.0, .23, expect_binned=False, expected_profile="PSFMoffat"),
    Case("broad-wings-lookup", "moffat", (2.9, 2.7, .25, 2.4), {"lookup": "auto"},
         .35, 3.0, .23, expect_lookup=True),
    Case("asymmetric-lookup", "penny", (1.28, 1.10, .28, .08, 2.7), {"lookup": "auto"},
         .40, 3.0, .40, asymmetric=True, expect_lookup=True),
    Case("subpixel-core", "gaussian", (.62, .68, .13), {}, .99, 6.0, .65,
         expect_binned=True, expect_lookup=True, core_feature=True),
)


def inject(case, seed):
    rng = np.random.default_rng(seed)
    y, x = np.indices((240, 240))
    sky = 70.0 + .027 * x + .014 * y
    signal = sky.copy()
    truth = []
    psf = models.psfmodel(case.profile, case.shape, npix=21, binned=True)
    if case.core_feature:
        knot = models.PSFGaussian([.22, .38, .3], npix=21, binned=True)
    for iy in range(16, 225, 16):
        for ix in range(16, 225, 16):
            xc, yc = np.array([ix, iy]) + rng.uniform(-.49, .49, 2)
            amp = np.exp(rng.uniform(np.log(50), np.log(7500)))
            box = psf.starbbox((xc, yc), signal.shape, psf.radius)
            stamp = psf(pars=[amp, xc, yc], bbox=box)
            if case.asymmetric:
                stamp += psf(pars=[.20 * amp, xc + 1.8, yc - 1.05], bbox=box)
            if case.core_feature:
                stamp += knot(pars=[1.65 * amp, xc + .85, yc - .60], bbox=box)
            signal[box.slices] += stamp
            truth.append((xc, yc, float(np.sum(stamp))))
    image = rng.poisson(signal).astype(float) + rng.normal(0., 3., signal.shape)
    return CCDData(image, error=np.sqrt(signal + 9), sky=sky), np.array(truth)


def match_sources(truth, catalog):
    measured = np.column_stack((catalog['x'], catalog['y']))
    separation, index = cKDTree(measured).query(truth[:, :2], distance_upper_bound=1.0)
    _, reverse = cKDTree(truth[:, :2]).query(measured, distance_upper_bound=1.0)
    candidates = np.flatnonzero(np.isfinite(separation))
    matched = candidates[reverse[index[candidates]] == candidates]
    return matched, index[matched], separation[matched]


def measure_subpixel_core(case, seed, image, truth, lookup_core):
    """Train on a separate exposure and score both PSFs on the same stars."""
    training, injected = inject(case, seed + 10000)
    seed_psf = models.PSFGaussian([.7, .7, 0.], npix=21, binned=True)
    training_sources = Table({'x': injected[:, 0], 'y': injected[:, 1],
                              'amp': injected[:, 2] / seed_psf.flux()})
    analytic, _, _, fitted, _ = getpsf.fitpsf(
        seed_psf, training, training_sources, fitradius=3., robust=True,
    )
    lookup = analytic.copy()
    table = getpsf._detector_lookup(analytic, training, fitted, core=lookup_core)
    lookup.lookup = table if isinstance(table, models.CoreLookup) else models.PSFEmpirical(
        table, lookup=True,
    )
    sources = Table({'x': truth[:, 0], 'y': truth[:, 1], 'amp': truth[:, 2] / analytic.flux()})
    baseline, _, _ = allfit.fit(analytic, image, sources, method='sequential',
                               fitradius=2.5, reskyiter=0, skyfit=False)
    corrected, _, _ = allfit.fit(lookup, image, sources, method='sequential',
                                fitradius=2.5, reskyiter=0, skyfit=False)
    return corrected, lookup, baseline


def measure(case, seed, lookup_core=None):
    image, truth = inject(case, seed)
    start = perf_counter()
    baseline = None
    if case.core_feature:
        catalog, psf, baseline = measure_subpixel_core(case, seed, image, truth, lookup_core)
    else:
        catalog, _, _, psf = run(image, npsfpix=21, ndetsigma=3, psfrobust=True, **case.options)
    if catalog is None or not len(catalog):
        raise RuntimeError('pipeline returned no sources')
    elapsed = perf_counter() - start
    matched, measured, separation = match_sources(truth, catalog)
    if not len(matched):
        raise RuntimeError('no catalog sources matched the injections')
    flux_column = 'flux' if case.core_feature else 'psfflux'
    flux = np.asarray(catalog[flux_column][measured])
    if not np.all(np.isfinite(flux)):
        raise RuntimeError('non-finite matched fluxes')
    error = 100 * (flux / truth[matched, 2] - 1)
    bright_cut = np.median(truth[:, 2])
    phase = np.max(np.abs(truth[:, :2] - np.round(truth[:, :2])), axis=1)
    subsets = {
        'bright': truth[matched, 2] >= bright_cut,
        'faint': truth[matched, 2] < bright_cut,
        'near_pixel_center': phase[matched] < .25,
        'near_pixel_edge': phase[matched] >= .25,
    }
    result = dict(
        case=case.name, seed=seed, injected=len(truth), detected=len(catalog), matched=len(matched),
        recovery=len(matched) / len(truth), unmatched_detections=len(catalog) - len(matched),
        median_flux_bias_pct=float(np.median(error)),
        median_absolute_flux_error_pct=float(np.median(np.abs(error))),
        centroid_rms_px=float(np.sqrt(np.mean(separation**2))),
        subset_flux_bias_pct={name: float(np.median(error[mask])) if np.any(mask) else None
                              for name, mask in subsets.items()},
        profile=type(psf).__name__, integrated=bool(psf.binned), lookup=bool(psf.haslookup),
        seconds=elapsed,
    )
    if baseline is not None:
        result['lookup_core_fwhm'] = lookup_core
        # The fixed input list preserves IDs even if a fit leaves the match radius.
        reference, reference_rows, reference_separation = match_sources(truth, baseline)
        common, first, second = np.intersect1d(matched, reference, return_indices=True)
        if not len(common):
            raise RuntimeError('no shared matches for analytic and lookup profiles')
        base_error = 100 * (baseline['flux'][reference_rows[second]] / truth[common, 2] - 1)
        result.update(common_matches=len(common),
                      analytic_flux_error_pct=float(np.median(np.abs(base_error))),
                      lookup_flux_error_pct=float(np.median(np.abs(error[first]))),
                      analytic_centroid_rms_px=float(np.sqrt(np.mean(reference_separation[second]**2))),
                      lookup_centroid_rms_px=float(np.sqrt(np.mean(separation[first]**2))),
                      analytic_subset_flux_bias_pct={
                          name: float(np.median(base_error[mask[first]])) if np.any(mask[first]) else None
                          for name, mask in subsets.items()
                      })
    return result


def checks(case, result):
    failures = []
    if result['recovery'] < case.min_recovery:
        failures.append(f'recovery below {case.min_recovery:.0%}')
    if result['median_absolute_flux_error_pct'] > case.max_flux_error_pct:
        failures.append(f'flux error above {case.max_flux_error_pct:g}%')
    if result['centroid_rms_px'] > case.max_centroid_rms_px:
        failures.append(f'centroid RMS above {case.max_centroid_rms_px:g} px')
    for key, expected in (('integrated', case.expect_binned), ('lookup', case.expect_lookup),
                          ('profile', case.expected_profile)):
        if expected is not None and result[key] != expected:
            failures.append(f'expected {key}={expected}')
    if case.core_feature and result['lookup_flux_error_pct'] >= result['analytic_flux_error_pct']:
        failures.append('lookup failed to improve flux recovery on shared stars')
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=[case.name for case in CASES], action='append')
    parser.add_argument('--seed', type=int, action='append', help='Repeat for multiple seeds.')
    parser.add_argument('--output', type=Path, help='Write a JSON report to this path.')
    parser.add_argument('--lookup-core', type=float, help='Fine core radius in FWHM for subpixel-core.')
    args = parser.parse_args()
    report = []
    for case in CASES:
        if args.case and case.name not in args.case:
            continue
        for seed in args.seed or (255, 901, 484):
            try:
                result = measure(case, seed, args.lookup_core)
                result['failures'] = checks(case, result)
                print(f"{case.name} [{seed}]  {result['recovery']:.1%} recovered  "
                      f"{result['median_absolute_flux_error_pct']:.2f}% flux error  "
                      f"{result['centroid_rms_px']:.3f} px centroid RMS  {result['seconds']:.2f} s")
            except Exception as exc:
                result = dict(case=case.name, seed=seed,
                              failures=[f'{type(exc).__name__}: {exc}'])
            for failure in result['failures']:
                print(f"FAIL {case.name} [{seed}]  {failure}")
            report.append(result)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return int(any(result['failures'] for result in report))


if __name__ == '__main__':
    raise SystemExit(main())
