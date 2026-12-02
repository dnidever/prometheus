"""Validate forced photometry on dithered synthetic exposures."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS

from prometheus import forced, models


def make_exposures(directory, size, exposures, seed, *, faint_count=0):
    rng = np.random.default_rng(seed)
    epoch = Time('2022-01-01')
    center = SkyCoord(359.9999, 32., unit='deg')
    offsets = np.linspace(-0.32 * size, 0.32 * size, 15)
    gx, gy = np.meshgrid(offsets, offsets)
    positions = np.column_stack((gx.ravel(), gy.ravel())) + rng.uniform(-1., 1., (225, 2))
    # Include a few pairs with overlapping wings.
    positions[1:80:16] = positions[:80:16] + [4., 1.]
    truth = center.spherical_offsets_by(.25 * positions[:, 0] * u.arcsec,
                                       .25 * positions[:, 1] * u.arcsec)
    motions = rng.uniform(-50., 50., (len(truth), 2))
    base_amp = np.exp(rng.uniform(np.log(600.), np.log(5500.), len(truth)))
    if faint_count:
        base_amp[-faint_count:] = 12.
    yy, xx = np.ogrid[:size, :size]
    files, truth_amp = [], []
    for i, year in enumerate(np.linspace(-2., 2., exposures)):
        angle = rng.uniform(-.22, .22)
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        wcs.wcs.crval = [center.ra.deg, center.dec.deg]
        wcs.wcs.crpix = size / 2 + rng.uniform(-6., 6., 2)
        wcs.wcs.cd = .25 / 3600 * np.array([
            [-np.cos(angle), np.sin(angle)], [np.sin(angle), np.cos(angle)],
        ])
        header = wcs.to_header()
        header['DATE-OBS'] = (epoch + year * u.yr).isot
        header['EXPTIME'] = 60
        header['FILTER'] = 'mock'
        position = truth.spherical_offsets_by(
            motions[:, 0] * year * u.mas, motions[:, 1] * year * u.mas,
        )
        x, y = wcs.world_to_pixel(position)
        amp = base_amp * rng.uniform(.82, 1.18, len(truth))
        truth_amp.append(amp)
        psf = models.PSFGaussian([1.2 + .15 * rng.random(), 1.32, angle], npix=15)
        sky = 100. + .018 * xx + .025 * yy
        counts = sky.copy()
        sources = Table({'amp': amp, 'x': x, 'y': y, 'sky': np.zeros(len(truth))})
        psf.add(counts, sources, nocopy=True)
        data = rng.poisson(counts) + rng.normal(0., 3., counts.shape)
        image = directory / f'epoch{i:02}.fits'
        fits.HDUList([fits.PrimaryHDU(data, header),
                      fits.ImageHDU(np.sqrt(counts + 9))]).writeto(image)
        files.append(image)
        detections = Table({'ra': position.ra.deg, 'dec': position.dec.deg,
                            'psfamp': amp, 'psfflux': amp * psf.flux()})
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(detections[:len(detections) - faint_count]),
                      fits.ImageHDU(), fits.ImageHDU(), *psf.tohdu()]).writeto(
                          image.with_name(image.stem + '_prometheus.fits'))
    initial = truth.spherical_offsets_by(
        rng.normal(0., 40., len(truth)) * u.mas, rng.normal(0., 40., len(truth)) * u.mas,
    )
    master = Table({'ra': initial.ra.deg, 'dec': initial.dec.deg})
    return files, master, epoch, truth, motions, np.asarray(truth_amp)


def peak_memory_bytes():
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == 'darwin' else peak * 1024


def validate(directory, size, exposures, seed, maxiter, ram_budget_mib=256):
    files, master, epoch, truth, motions, truth_amp = make_exposures(
        directory, size, exposures, seed,
    )
    scratch = directory / 'scratch'
    scratch.mkdir()
    start = perf_counter()
    objects, measurements = forced.forced(files, mastertab=master, refepoch=epoch,
                                          scratch_dir=scratch, maxiter=maxiter, verbose=False,
                                          ram_budget_mib=ram_budget_mib)
    elapsed = perf_counter() - start
    measured = measurements['npix'] > 0
    reference = SkyCoord(objects['cenra'], objects['cendec'], unit='deg')
    motion_diff = np.column_stack((objects['cenpmra'], objects['cenpmdec'])) - motions
    expected = truth_amp[measurements['imindex'], measurements['objindex']]
    flux_error = measurements['amp'][measured] / expected[measured] - 1.
    return dict(
        exposure_count=exposures, size_px=size, stars=len(truth), expected_measurements=exposures*len(truth),
        measured=int(np.count_nonzero(measured)), motion_fitted=int(np.count_nonzero(objects['pm_fitted'])),
        converged=int(np.count_nonzero(objects['converged'])), sweeps=int(max(objects['niter'])),
        median_position_error_mas=float(np.median(reference.separation(truth).mas)),
        median_absolute_motion_component_error_mas_per_year=float(np.median(np.abs(motion_diff))),
        median_absolute_flux_error_pct=100.*float(np.median(np.abs(flux_error))),
        ram_budget_mib=ram_budget_mib,
        **{key: value for key, value in objects.meta.items() if key.startswith("residual_")},
        scratch_cleaned=not any(scratch.iterdir()), seconds=elapsed,
        process_peak_memory_bytes=peak_memory_bytes(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--exposures', type=int, default=10)
    parser.add_argument('--seed', type=int, default=411)
    parser.add_argument('--maxiter', type=int, default=50)
    parser.add_argument('--ram-budget-mib', type=float, default=256,
                        help='RAM cache budget for exposure planes. Use 0 to force memory mapping.')
    parser.add_argument('--scratch-dir', type=Path, help='Parent directory for temporary FITS and residual files.')
    parser.add_argument('--output', type=Path, help='Write the JSON report to this path.')
    args = parser.parse_args()
    if args.size < 512 or args.exposures < 3:
        parser.error('use images at least 512 pixels wide and at least three exposures')
    with TemporaryDirectory(prefix='prometheus-validation-', dir=args.scratch_dir) as directory:
        report = validate(Path(directory), args.size, args.exposures, args.seed, args.maxiter,
                          args.ram_budget_mib)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return int(not (
        report['scratch_cleaned'] and report['measured'] == report['expected_measurements']
        and report['motion_fitted'] == report['stars'] and report['converged'] >= .95 * report['stars']
        and report['median_position_error_mas'] < 10
        and report['median_absolute_motion_component_error_mas_per_year'] < 5
        and report['median_absolute_flux_error_pct'] < 3
    ))


if __name__ == '__main__':
    raise SystemExit(main())
