"""Compare analytic and lookup-corrected PSF families on the same F277W mock."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from prometheus import CCDData, allfit, getpsf, models

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('fixture', type=Path, help='Directory from make_allstar_fixture.py.')
parser.add_argument('--dao-bin', type=Path, required=True,
                    help='Directory with the DAOPHOT and ALLSTAR executables.')
parser.add_argument('--output-dir', type=Path, default=Path.cwd())
args = parser.parse_args()
fixture = args.fixture.resolve()
args.output_dir.mkdir(parents=True, exist_ok=True)
run = Path(mkdtemp(prefix='psf-families-', dir=args.output_dir))
print(run, flush=True)
data = fits.getdata(fixture / 'mock.fits').astype(float)
error = fits.getdata(fixture / 'mock.err.fits').astype(float)
mask = fits.getdata(fixture / 'mock.mask.fits').astype(bool)
truth = Table.read(fixture / 'truth.fits')
ny, nx = data.shape
xy = np.column_stack((truth['x'], truth['y']))
neighbor = cKDTree(xy).query(xy, k=2)[0][:,1]
ix, iy = np.rint(xy).astype(int).T
dist_mask = distance_transform_edt(~mask)[iy, ix]
safe = ((neighbor > 12.) & (dist_mask > 11.) & (ix > 12) & (iy > 12)
        & (ix < nx - 13) & (iy < ny - 13))
rank = np.flatnonzero(safe)[np.argsort(truth['flux'][safe])[::-1]]
training, calibration = rank[:80], rank[80:160]
assert len(calibration) == len(training) == 80
print(f'{len(training)} PSF stars and {len(calibration)} separate zero-point stars', flush=True)
ap_lines = (fixture / 'mock.ap').read_text().splitlines()
assert len(ap_lines) == len(truth) + 3

families = [
    ('gaussian', 1, models.PSFGaussian, [.80, .80, 0.]),
    ('moffat', 3, models.PSFMoffat, [1.35, 1.35, 0., 2.5]),
    ('penny', 6, models.PSFPenny, [.80, .80, 0., .04, 1.4]),
]
image = CCDData(data, error=error, mask=mask, sky=np.full(data.shape, 100.))

def command(program, directory, reply):
    start = perf_counter()
    with (directory / f'{program}.log').open('w') as log:
        subprocess.run([str(args.dao_bin.resolve() / program)], cwd=directory, input=reply, text=True,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    return perf_counter() - start

def summarize(catalog):
    ii = np.asarray(catalog['id'], dtype=int) - 1
    displacement = np.hypot(catalog['x'] - xy[ii,0], catalog['y'] - xy[ii,1])
    scale = np.asarray(catalog['flux']) / np.asarray(truth['flux'][ii])
    matched = (displacement <= 1.) & np.isfinite(scale) & (scale > 0)
    use_zero = np.isin(ii, calibration) & matched
    zeropoint = np.median(scale[use_zero])
    evaluate = matched & ~np.isin(ii, np.r_[training, calibration])
    pct = 100. * (scale[evaluate] / zeropoint - 1.)
    return dict(rows=len(catalog), matched=int(matched.sum()), evaluated=int(evaluate.sum()),
                photometric_scale=float(zeropoint), fractional_bias_pct=float(np.median(pct)),
                median_abs_flux_error_pct=float(np.median(abs(pct))),
                abs_flux_error_p90_pct=float(np.percentile(abs(pct), 90)),
                centroid_rms_px=float(np.sqrt(np.mean(displacement[evaluate]**2))))

results = []
for family, model_id, psf_type, params in families:
    for lookup in (False, True):
        variant = run / f'{family}-{int(lookup)}'
        variant.mkdir()
        (variant / 'mock.fits').symlink_to(fixture / 'mock.fits')
        shutil.copyfile(fixture / 'mock.ap', variant / 'mock.ap')
        (variant / 'mock.lst').write_text(
            '\n'.join(ap_lines[:3] + [ap_lines[i+3] for i in training]) + '\n')
        (variant / 'daophot.opt').write_text(
            f'RE=3\nGA=2\nFW=1.9\nFI=4\nPS=8\nAN={model_id}\n'
            f'VA={0 if lookup else -1}\nWA=0\nPE=0\nPR=0\n')
        (variant / 'allstar.opt').write_text('FI=4\nRE=1\nWA=0\nPE=0\nPR=0\nIS=0\nOS=0\n')
        dao_psf_time = command('daophot', variant,
                               'attach mock.fits\npsf\nmock.ap\nmock.lst\nmock.psf\nexit\n')
        header = (variant / 'mock.psf').read_text().splitlines()[0].split()
        assert header[0] == {'gaussian':'GAUSSIAN', 'moffat':'MOFFAT25', 'penny':'PENNY1'}[family]
        assert (int(header[3]) > 0) == lookup, header
        dao_fit_time = command('allstar', variant,
                               '\nmock.fits\nmock.psf\nmock.ap\nmock.als\ndaores.fits\n')
        log = (variant / 'allstar.log').read_text()
        assert f'{len(truth):8d} stars.' in log and 'Corrupt star data' not in log
        rows = np.loadtxt(variant / 'mock.als', skiprows=3, ndmin=2)
        dao = Table(dict(id=rows[:,0].astype(int), x=rows[:,1]-1., y=rows[:,2]-1.,
                         flux=10**(.4*(25.-rows[:,3]))))
        item = dict(family=family, lookup=lookup, allstar_psf_seconds=dao_psf_time,
                    allstar_fit_seconds=dao_fit_time, allstar=summarize(dao))
        print(family, lookup, 'ALLSTAR', dao_psf_time, dao_fit_time, item['allstar'], flush=True)
        start_psf = psf_type(params, npix=17, binned=True)
        seed = Table(dict(id=truth['id'], x=truth['seed_x'], y=truth['seed_y'],
                          amp=truth['seed_flux']/start_psf.flux()))
        start = perf_counter()
        psf, *_ = getpsf.getpsf(start_psf, image.copy(), seed[training],
                                fitradius=4., robust=True, lookup=lookup, lookup_korder=1)
        item['prometheus_psf_seconds'] = perf_counter() - start
        assert psf.haslookup == lookup
        scale = psf.flux_scale(seed['x'], seed['y'])
        seed['amp'] = truth['seed_flux'] / scale
        frame = image.copy()
        start = perf_counter()
        prom, _, _ = allfit.fit(psf, frame, seed, method='sequential', fitradius=4.,
                                maxiter=30, reskyiter=0, skyfit=False)
        item['prometheus_fit_seconds'] = perf_counter() - start
        item['prometheus'] = summarize(prom)
        item['prometheus_profile_parameters'] = list(psf.params)
        print(family, lookup, 'Prometheus', item['prometheus_psf_seconds'],
              item['prometheus_fit_seconds'], item['prometheus'], flush=True)
        results.append(item)
        (run / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
