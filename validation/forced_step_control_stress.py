"""Stress test of forced step control: faint sources beside bright ones.

Each scene has six bright stars with a faint companion 1.2-2 px away and
six isolated faint sources, observed at 12 epochs over 6 years, with an
optional PSF-width mismatch between the data and the model. Reports the
separation from the truth at the reference epoch, the sweep count and the
unconverged fraction for each forced() configuration.

Run from the repository root: python validation/forced_step_control_stress.py
Takes a few minutes; for checks on a workstation or cluster node.
"""
import sys, pathlib, tempfile
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from prometheus import forced, models

def make(tmp, seed, mismatch=1.12, comp=120.):
    rng = np.random.default_rng(seed)
    refepoch = Time('2022-01-01')
    years = np.linspace(-3, 3, 12)
    center = SkyCoord(80.0, -69.5, unit='deg')
    # 6 bright stars, each with a faint companion 1.2-2 px away; 6 isolated faint ones.
    nb = 6
    bx = rng.uniform(-9, 9, nb); by = rng.uniform(-9, 9, nb)
    ang = rng.uniform(0, 2*np.pi, nb); sep = rng.uniform(1.2, 2.0, nb) * 0.26
    fx = bx + sep*np.cos(ang); fy = by + sep*np.sin(ang)
    ix = rng.uniform(-9, 9, nb); iy = rng.uniform(-9, 9, nb)
    e = np.concatenate([bx, fx, ix]); n = np.concatenate([by, fy, iy])
    truth = center.spherical_offsets_by(e*u.arcsec, n*u.arcsec)
    amps = np.concatenate([np.full(nb, 30000.), np.full(nb, comp), np.full(nb, 120.)])
    pm = rng.normal(0, 2, (3*nb, 2))
    files = []
    for i, yr in enumerate(years):
        w = WCS(naxis=2); w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        w.wcs.crval = [center.ra.deg, center.dec.deg]; w.wcs.crpix = [41 + rng.uniform(-2, 2), 41 + rng.uniform(-2, 2)]
        w.wcs.cd = 0.26/3600*np.array([[-1, 0], [0, 1]])
        h = w.to_header(); h['DATE-OBS'] = (refepoch + yr*u.yr).isot; h['EXPTIME'] = 90; h['FILTER'] = 'r'
        fw = 1.6 + 0.2*rng.random()
        model_psf = models.PSFGaussian([fw, fw*1.05, 0.0], npix=19)
        true_psf = models.PSFGaussian([fw*mismatch, fw*1.05*mismatch, 0.03], npix=19)   # mismatch
        pos = truth.spherical_offsets_by(pm[:, 0]*yr*u.mas, pm[:, 1]*yr*u.mas)
        x, y = w.world_to_pixel(pos)
        yy, xx = np.indices((82, 82))
        sig = np.full(xx.shape, 400.)
        true_psf.add(sig, Table({'amp': amps, 'x': x, 'y': y, 'sky': np.zeros(len(x))}), nocopy=True)
        img = rng.poisson(sig) + rng.normal(0, 5, sig.shape)
        p = tmp / f'e{i}.fits'
        fits.HDUList([fits.PrimaryHDU(img, h), fits.ImageHDU(np.sqrt(sig + 25))]).writeto(p)
        det = Table({'ra': pos.ra.deg, 'dec': pos.dec.deg, 'psfamp': amps, 'psfflux': amps*model_psf.flux()})
        ph = model_psf.tohdu(); ph = ph if isinstance(ph, fits.HDUList) else [ph]
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(det), fits.ImageHDU(), fits.ImageHDU(), *ph]).writeto(tmp / f'e{i}_prometheus.fits')
        files.append(p)
    start = truth.spherical_offsets_by(rng.normal(0, 30, 3*nb)*u.mas, rng.normal(0, 30, 3*nb)*u.mas)
    return files, Table({'ra': start.ra.deg, 'dec': start.dec.deg}), refepoch, truth, nb

import itertools
cases = {'visit': {}, 'source': dict(step_control='source'),
         'source+snr5': dict(step_control='source', min_astrometric_snr=5.),
         'source+prior30': dict(step_control='source', position_prior_mas=30.)}
for mismatch, comp in ((1.03, 120.), (1.03, 1500.), (1.0, 120.)):
    rows = {k: [] for k in cases}
    for seed in range(3):
        tmp = pathlib.Path(tempfile.mkdtemp())
        files, master, ep, truth, nb = make(tmp, seed, mismatch, comp)
        for k, opt in cases.items():
            t, m = forced.forced(files, mastertab=master, refepoch=ep, verbose=False, maxiter=40, **opt)
            d = SkyCoord(t['cenra'], t['cendec'], unit='deg').separation(truth).mas
            rows[k].append((d[:nb], d[nb:2*nb], d[2*nb:], t['niter'], t['converged']))
    for k in cases:
        b, c, s_, it, cv = (np.concatenate([r[j] for r in rows[k]]) for j in range(5))
        print(f'mis {mismatch} comp {comp:5.0f} {k:14s} bright med {np.median(b):5.1f} max {b.max():5.1f} | comp med {np.median(c):6.1f} max {c.max():5.0f} '
              f'| iso med {np.median(s_):5.1f} max {s_.max():5.0f} | niter med {np.median(it):4.1f} unconv {np.mean(~cv):.2f}')
