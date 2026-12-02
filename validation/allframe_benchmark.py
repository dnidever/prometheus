"""Compare the two multi-exposure fitters on the shipped ten-visit fixture."""
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from unittest.mock import patch
import argparse
import json
import subprocess

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from scipy.spatial import cKDTree
from astropy.wcs import WCS

from prometheus import forced, models
from validation.forced import make_exposures

EXECUTABLES = None
RADIUS = 3.0
SIZE = 512
SEED = 411

def run_command(name, folder, label, prompts):
    start = perf_counter()
    with (folder / f'{label}.log').open('w') as log:
        subprocess.run([str(EXECUTABLES / name)], cwd=folder, input=prompts,
                       text=True, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=1800)
    return perf_counter() - start

def pixels(wcs, sky):
    return np.column_stack(wcs.world_to_pixel(sky)) + 1

def dao_header():
    fields = ' NL    NX    NY  LOWBAD HIGHBAD  THRESH     AP1  PH/ADU  RNOISE    FRAD\n'
    return fields + f' {1:2d}{SIZE:6d}{SIZE:6d}' + ''.join(
        f'{v:8.1f}' for v in (0, 32000, 4, 6, 1, 3, RADIUS)) + '\n\n'

def write_seed_catalog(path, xy, flux):
    with path.open('w') as out:
        out.write(dao_header())
        for i, ((x, y), value) in enumerate(zip(xy, flux), 1):
            sky = 100 + .018 * (x - 1) + .025 * (y - 1)
            mag = 25 - 2.5 * np.log10(value)
            out.write(f'{i:7d}{x:11.5f}{y:11.5f}{mag:11.6f}{.02:10.4f}{sky:11.4f}\n')

def summarize_flux(flux, expected, calibration_stars):
    good = np.isfinite(flux) & (flux > 0)
    ratio = flux / expected
    calibration = np.nanmedian(np.where(good[:, calibration_stars],
                                        ratio[:, calibration_stars], np.nan), axis=1)
    evaluation = good.copy()
    evaluation[:, calibration_stars] = False
    raw_error = 100 * (ratio[evaluation] - 1)
    error = 100 * ((ratio / calibration[:, None])[evaluation] - 1)
    return dict(measurements=int(good.sum()), evaluated=int(evaluation.sum()),
                median_absolute_flux_error_pct=float(np.median(abs(error))),
                raw_median_absolute_flux_error_pct=float(np.median(abs(raw_error))),
                p90_absolute_flux_error_pct=float(np.percentile(abs(error), 90)),
                median_flux_bias_pct=float(np.median(error)),
                per_visit_flux_scale=calibration.tolist())

def make_large_exposures(folder, size, visits, seed, nstars):
    """Scale the original dither, noise, motion, and PSF recipe."""
    rng = np.random.default_rng(seed)
    epoch = Time('2022-01-01')
    center = SkyCoord(359.9999, 32., unit='deg')
    nside = int(np.ceil(np.sqrt(nstars)))
    axis = np.linspace(-0.35 * size, 0.35 * size, nside)
    gx, gy = np.meshgrid(axis, axis)
    positions = np.column_stack((gx.ravel(), gy.ravel()))[:nstars]
    positions += rng.uniform(-1., 1., positions.shape)
    paired = np.arange(0, nstars - 1, 40)
    positions[paired + 1] = positions[paired] + [4., 1.]
    truth = center.spherical_offsets_by(.25 * positions[:, 0] * u.arcsec,
                                       .25 * positions[:, 1] * u.arcsec)
    motions = rng.uniform(-50., 50., (nstars, 2))
    base_amp = np.exp(rng.uniform(np.log(600.), np.log(5500.), nstars))
    yy, xx = np.ogrid[:size, :size]
    files, truth_amp = [], []
    oy, ox = np.mgrid[-8:9, -8:9]
    for i, year in enumerate(np.linspace(-2., 2., visits)):
        angle = rng.uniform(-.22, .22)
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        wcs.wcs.crval = [center.ra.deg, center.dec.deg]
        wcs.wcs.crpix = size / 2 + rng.uniform(-6., 6., 2)
        wcs.wcs.cd = .25 / 3600 * np.array([
            [-np.cos(angle), np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        header = wcs.to_header()
        header['DATE-OBS'] = (epoch + year * u.yr).isot
        header['EXPTIME'], header['FILTER'] = 60, 'mock'
        pos = truth.spherical_offsets_by(motions[:, 0] * year * u.mas,
                                         motions[:, 1] * year * u.mas)
        x, y = wcs.world_to_pixel(pos)
        amp = base_amp * rng.uniform(.82, 1.18, nstars)
        truth_amp.append(amp)
        sx, sy = 1.2 + .15 * rng.random(), 1.32
        psf = models.PSFGaussian([sx, sy, angle], npix=15)
        counts = 100. + .018 * xx + .025 * yy
        for start in range(0, nstars, 1024):
            sl = slice(start, start + 1024)
            px = np.floor(x[sl]).astype(int)[:, None, None] + ox
            py = np.floor(y[sl]).astype(int)[:, None, None] + oy
            dx = px - x[sl, None, None]
            dy = py - y[sl, None, None]
            u1 = np.cos(angle) * dx + np.sin(angle) * dy
            v1 = -np.sin(angle) * dx + np.cos(angle) * dy
            shape = np.exp(-.5 * ((u1/sx)**2 + (v1/sy)**2))
            shape[dx**2 + dy**2 > psf.radius**2] = 0
            ix, iy = np.broadcast_arrays(px, py)
            assert ix.min() >= 0 and iy.min() >= 0 and ix.max() < size and iy.max() < size
            np.add.at(counts, (iy, ix), amp[sl, None, None] * shape)
        data = rng.poisson(counts) + rng.normal(0., 3., counts.shape)
        image = folder / f'epoch{i:02}.fits'
        header['GAIN'], header['RDNOISE'], header['SKYADU'], header['BUNIT'] = 1., 3., 100., 'adu'
        fits.HDUList([fits.PrimaryHDU(data.astype(np.float32), header),
                      fits.ImageHDU(np.sqrt(counts + 9).astype(np.float32))]).writeto(image)
        cat = Table({'ra': pos.ra.deg, 'dec': pos.dec.deg,
                     'psfamp': amp, 'psfflux': amp * psf.flux()})
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(cat),
                      fits.ImageHDU(), fits.ImageHDU(), *psf.tohdu()]).writeto(
                          image.with_name(image.stem + '_prometheus.fits'))
        files.append(image)
        print(f'Generated {i+1}/{visits} visits', flush=True)
    initial = truth.spherical_offsets_by(
        rng.normal(0., 40., nstars) * u.mas, rng.normal(0., 40., nstars) * u.mas)
    master = Table({'ra': initial.ra.deg, 'dec': initial.dec.deg})
    return files, master, epoch, truth, motions, np.asarray(truth_amp)

def main(repeats, nstars, visits, maxiter, ram_budget, output_dir, freeze_converged):
    folder = Path(mkdtemp(prefix=f'{visits}-visits-{nstars}-stars-', dir=output_dir))
    print(folder, flush=True)
    if nstars == 225:
        files, master, epoch, truth, motions, amps = make_exposures(folder, SIZE, visits, SEED)
    else:
        files, master, epoch, truth, motions, amps = make_large_exposures(
            folder, SIZE, visits, SEED, nstars)
    headers, wcs, truth_flux, truth_pixels = [], [], [], []
    for i, file in enumerate(files):
        with fits.open(file, mode='update') as hdus:
            hdus[0].data = hdus[0].data.astype(np.float32)
            h = hdus[0].header
            h['GAIN'], h['RDNOISE'], h['SKYADU'], h['BUNIT'] = 1., 3., 100., 'adu'
            headers.append(h.copy())

        wcs.append(WCS(headers[-1]))
        companion = file.with_name(file.stem + '_prometheus.fits')
        psf = models.read(companion, 4)
        cat = Table.read(companion, 1)
        visit_truth = SkyCoord(cat['ra'], cat['dec'], unit='deg')
        truth_pixels.append(pixels(wcs[-1], visit_truth))
        truth_flux.append(amps[i] * psf.flux())
        write_seed_catalog(file.with_suffix('.als'), truth_pixels[-1], truth_flux[-1])
    truth_flux, truth_pixels = np.asarray(truth_flux), np.asarray(truth_pixels)

    # Fit a Gaussian in the DAOPHOT convention from isolated bright stars.
    (folder / 'daophot.opt').write_text(
        f'RE=3\nGA=1\nFW=3.1\nFI={RADIUS}\nPS=7\nAN=1\nVA=-1\nWA=0\nPE=0\nPR=0\n')
    psf_setup, dao_radii, training_ids = [], [], set()
    for i, file in enumerate(files):
        stem = file.stem
        distance = cKDTree(truth_pixels[i]).query(truth_pixels[i], k=2)[0][:, 1]
        isolated = np.flatnonzero(distance > (14. if nstars == 225 else 9.))
        training = isolated[np.argsort(truth_flux[i, isolated])[-40:]]
        training_ids.update(training)
        lines = file.with_suffix('.als').read_text().splitlines()
        file.with_suffix('.lst').write_text(
            '\n'.join(lines[:3] + [lines[k + 3] for k in training]) + '\n')
        psf_setup.append(run_command(
            'daophot', folder, f'{stem}-daophot',
            f'attach {file.name}\npsf\n{stem}.als\n{stem}.lst\n{stem}.psf\nexit\n'))
        psf_lines = file.with_suffix('.psf').read_text().splitlines()
        assert psf_lines[0].split()[0] == 'GAUSSIAN'
        # RAT=1 in the local ALLFRAME build overrides the input FRAD.
        hwhm_x, hwhm_y = map(float, psf_lines[1].split())
        dao_radii.append(min(25.99, np.hypot(2., 1.4 * (hwhm_x + hwhm_y))))
    candidates = np.array([i for i in range(len(master)) if i not in training_ids])
    rng = np.random.default_rng(1301)
    calibration_stars = np.sort(rng.choice(candidates, size=40, replace=False))

    # ALLFRAME maps each visit's one-based pixels to the first visit's grid.
    points = np.array([[.1, .1], [.9, .1], [.1, .9], [.9, .9]]) * SIZE
    design = np.column_stack((np.ones(len(points)), points))
    mch = []
    for image, visit_wcs in zip(files, wcs):
        sky = visit_wcs.pixel_to_world(*(points - 1).T)
        transform = np.linalg.lstsq(design, pixels(wcs[0], sky), rcond=None)[0]
        assert np.max(abs(design @ transform - pixels(wcs[0], sky))) < 1e-6
        mch.append(f"'{image.stem}.als' " + ' '.join(f'{v:.12f}' for v in transform.ravel()) + ' 0.0')
    (folder / 'visits.mch').write_text('\n'.join(mch) + '\n')
    seed = SkyCoord(master['ra'], master['dec'], unit='deg')
    write_seed_catalog(folder / 'master.als', pixels(wcs[0], seed), np.median(truth_flux, axis=0))
    (folder / 'allframe.opt').write_text(f'GE=0\nWA=1\nMI=5\nMA={maxiter}\nPE=0\nPR=0\n')

    report = dict(stars=len(master), exposures=visits, size=SIZE, seed=SEED, maxiter=maxiter, ram_budget_mib=ram_budget, freeze_converged=freeze_converged,
                  fitting_radii_px=dao_radii, dao_psf_setup_seconds=sum(psf_setup),
                  calibration_ids=(calibration_stars+1).tolist(), allframe=[],
                  prometheus_static=[], prometheus_static_10=[], prometheus_motion=[])
    def write_report():
        (folder / 'results.json').write_text(json.dumps(report, indent=2) + '\n')

    getimageinfo = forced.getimageinfo
    def with_fit_radius(*args, **kwargs):
        info = getimageinfo(*args, **kwargs)
        for visit, radius in zip(info, dao_radii, strict=True):
            visit['fitradius'] = radius
        return info

    for repeat in range(repeats):
        for suffix in ('*.alf', '*.bck', '*.nmg', '*.tfr', '*j.fits', '*k.fits'):
            for output in folder.glob(suffix):
                output.unlink()
        elapsed = run_command('allframe', folder, f'allframe-{repeat}', '\nvisits.mch\nmaster.als\n')
        observed_flux = np.full_like(truth_flux, np.nan)
        offsets = []
        for i, file in enumerate(files):
            alf = file.with_suffix('.alf')
            actual_radius = float(alf.read_text().splitlines()[1].split()[-1])
            assert abs(actual_radius - dao_radii[i]) < 0.0051
            rows = np.loadtxt(alf, skiprows=3, ndmin=2)
            idx = rows[:, 0].astype(int) - 1
            assert len(idx) and len(idx) == len(set(idx)) and np.all((idx >= 0) & (idx < len(truth)))
            observed_flux[i, idx] = 10 ** (.4 * (25 - rows[:, 3]))
            offsets.extend(np.linalg.norm(rows[:, 1:3] - truth_pixels[i, idx], axis=1))
        master_out = np.loadtxt(folder / 'visits.nmg', skiprows=3, ndmin=2)
        assert len(master_out)
        ids = master_out[:, 0].astype(int) - 1
        master_coords = wcs[0].pixel_to_world(*(master_out[:, 1:3] - 1).T)
        result = summarize_flux(observed_flux, truth_flux, calibration_stars)
        result.update(seconds=elapsed, sources=len(ids), sweeps=int(np.max(master_out[:, 5])),
                      median_epoch_position_error_mas=float(np.median(offsets) * 250.),
                      median_reference_position_error_mas=float(np.median(master_coords.separation(truth[ids]).mas)))
        report['allframe'].append(result)
        print('ALLFRAME', result, flush=True)
        write_report()

        modes = [('prometheus_static', False, maxiter), ('prometheus_motion', True, maxiter)]
        if nstars == 225:
            modes.insert(1, ('prometheus_static_10', False, 10))
        for report_key, motion, sweeps in modes:
            with patch.object(forced, 'getimageinfo', with_fit_radius):
                t0 = perf_counter()
                objects, measures = forced.forced(files, mastertab=master, refepoch=epoch,
                                                  fitpm=motion, verbose=True, maxiter=sweeps,
                                                  ram_budget_mib=ram_budget, freeze_converged=freeze_converged)
                elapsed = perf_counter() - t0
            flux = np.full_like(truth_flux, np.nan)
            good = measures['npix'] > 0
            flux[measures['imindex'][good], measures['objindex'][good]] = measures['flux'][good]
            fitted = SkyCoord(objects['cenra'], objects['cendec'], unit='deg')
            fitted_positions = fitted[measures['objindex'][good]]
            rates = np.column_stack((objects['cenpmra'], objects['cenpmdec']))
            times = np.array([(Time(h['DATE-OBS']) - epoch).to_value(u.yr) for h in headers])
            i_visit = np.asarray(measures['imindex'][good])
            i_source = np.asarray(measures['objindex'][good])
            pos = fitted_positions.spherical_offsets_by(
                rates[i_source, 0] * times[i_visit] * u.mas,
                rates[i_source, 1] * times[i_visit] * u.mas)
            offsets = np.empty(len(i_visit))
            for i, visit_wcs in enumerate(wcs):
                use = i_visit == i
                offsets[use] = np.linalg.norm(
                    pixels(visit_wcs, pos[use]) - truth_pixels[i, i_source[use]], axis=1)
            result = summarize_flux(flux, truth_flux, calibration_stars)
            result.update(seconds=elapsed, sources=len(objects),
                          sweeps=int(max(objects['niter'])), converged=int(sum(objects['converged'])),
                          residual_ram_exposures=int(objects.meta['residual_ram_exposures']),
                          residual_disk_exposures=int(objects.meta['residual_disk_exposures']),
                          median_epoch_position_error_mas=float(np.median(offsets) * 250.),
                          median_reference_position_error_mas=float(np.median(fitted.separation(truth).mas)),
                          median_absolute_motion_component_error_mas_per_year=(
                              float(np.median(abs(rates - motions))) if motion else None))
            report[report_key].append(result)
            print(report_key, result, flush=True)
            write_report()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--stars', type=int, default=225)
    parser.add_argument('--visits', type=int, default=10)
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--maxiter', type=int, default=50)
    parser.add_argument('--ram-budget', type=float, default=256)
    parser.add_argument('--dao-bin', type=Path, required=True,
                        help='Directory with the DAOPHOT and ALLFRAME executables.')
    parser.add_argument('--output-dir', type=Path, default=Path.cwd())
    parser.add_argument('--no-freeze', action='store_true', help='Refit every source on each sweep.')
    args = parser.parse_args()
    EXECUTABLES = args.dao_bin.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    SIZE = args.size
    main(args.repeats, args.stars, args.visits, args.maxiter, args.ram_budget, args.output_dir, not args.no_freeze)
