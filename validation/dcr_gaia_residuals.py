"""Test the DCR model on real exposures, without the forced fit.

For every single-exposure catalog (one CCD cutout), match to Gaia DR3
propagated to the exposure epoch and regress the astrometric residuals
(catalog minus Gaia) on colour, with a constant, a linear field term and a
magnitude term absorbed (prometheus.dcr.colour_slopes). The WCS was fit to
Gaia stars of all colours, so it takes up the mean-colour refraction; what
remains is the colour slope s (mas per mag of Gaia BP-RP).

The DCR model (DCR_PLAN.md) predicts s = k1_band tan z u, with u the unit
vector toward the zenith (parallactic angle). The summary step tests that
directly, per band:
  - s along u against tan z: a line through the origin with slope k1;
  - s perpendicular to u: zero;
  - the angle of s against the parallactic angle: equal;
  - the quadratic colour term k2, from the same fits with a colour^2 term.

Kept separate from the forced validation. Two steps:

  python validation/dcr_gaia_residuals.py measure --cutouts DIR --gaia GAIA.fits \
      --out slopes_000.fits [--start 0 --stop 200]
  python validation/dcr_gaia_residuals.py summary slopes_*.fits --outdir DIR

measure expects DIR/*_prometheus.fits catalogs (columns ra, dec, x, y,
x_error, y_error, psfmag_error) next to their images, whose primary header
has the WCS, MJD-OBS, EXPTIME, FILTER and AIRMASS. Its output is written in
one step, so an interrupted job can be rerun.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'prometheus'))
try:
    import dcr  # noqa: E402  (pure numpy/astropy; avoids importing the compiled package)
except ModuleNotFoundError:
    # Outside a source checkout (e.g. testing an installed wheel).
    from prometheus import dcr  # noqa: E402

GAIA_EPOCH_JYEAR = 2016.0


# ---------------------------------------------------------------- measuring

def load_gaia(path, gmax=20.5, isolation_arcsec=2.0):
    """Gaia DR3 stars good enough as astrometric references, isolated."""
    g = Table.read(path)
    allpos = SkyCoord(np.asarray(g['ra'], float), np.asarray(g['dec'], float), unit='deg')
    # Any other Gaia source within isolation_arcsec spoils the centroid.
    _, sep, _ = allpos.match_to_catalog_sky(allpos, nthneighbor=2)
    col = lambda name: np.asarray(g[name], float)
    ok = (np.isfinite(col('pmra')) & np.isfinite(col('phot_bp_mean_mag'))
          & np.isfinite(col('phot_rp_mean_mag')) & (col('ruwe') < 1.4)
          & (col('ipd_frac_multi_peak') < 5) & (col('phot_g_mean_mag') < gmax)
          & (sep.arcsec > isolation_arcsec))
    return dict(ra=col('ra')[ok], dec=col('dec')[ok], pmra=col('pmra')[ok], pmdec=col('pmdec')[ok],
                ra_error=col('ra_error')[ok], dec_error=col('dec_error')[ok],
                pmra_error=col('pmra_error')[ok], pmdec_error=col('pmdec_error')[ok],
                gmag=col('phot_g_mean_mag')[ok],
                color=col('phot_bp_mean_mag')[ok] - col('phot_rp_mean_mag')[ok],
                held=((np.asarray(g['source_id']) >> 7) & 1) == 1)


def gaia_at(gaia, jyear):
    """Gaia positions (deg) and per-axis errors (mas) at an epoch."""
    dt = jyear - GAIA_EPOCH_JYEAR
    dec = gaia['dec'] + gaia['pmdec'] * dt / 3.6e6
    ra = gaia['ra'] + gaia['pmra'] * dt / 3.6e6 / np.cos(np.deg2rad(dec))
    err = np.sqrt(0.5 * (gaia['ra_error']**2 + gaia['dec_error']**2
                         + (gaia['pmra_error']**2 + gaia['pmdec_error']**2) * dt**2))
    return ra, dec, err


def measure_cutout(catfile, gaia, match_arcsec=0.4, max_magerr=0.1, min_stars=20, floor_mas=20.0):
    """One row of colour-slope measurements for a cutout, or None."""
    image = catfile.replace('_prometheus.fits', '.fits')
    header = fits.getheader(image)
    wcs = WCS(header)
    cat = Table.read(catfile, 1)
    mjd = float(header['MJD-OBS']) + 0.5 * float(header.get('EXPTIME', 0.0)) / 86400.0
    jd = mjd + 2400000.5
    jyear = 2000.0 + (jd - 2451545.0) / 365.25
    scale = float(np.mean(proj_plane_pixel_scales(wcs))) * 3.6e6     # mas / pixel
    ok = (np.isfinite(cat['ra']) & np.isfinite(cat['x_error']) & np.isfinite(cat['y_error'])
          & (np.asarray(cat['psfmag_error']) < max_magerr))
    cat = cat[ok]
    if len(cat) < min_stars:
        return None
    gra, gdec, gerr = gaia_at(gaia, jyear)
    cpos = SkyCoord(np.asarray(cat['ra'], float), np.asarray(cat['dec'], float), unit='deg')
    center = SkyCoord(np.median(cpos.ra.deg), np.median(cpos.dec.deg), unit='deg')
    near = SkyCoord(gra, gdec, unit='deg').separation(center).deg < 0.3
    if np.count_nonzero(near) < min_stars:
        return None
    gidx = np.flatnonzero(near)
    gpos = SkyCoord(gra[gidx], gdec[gidx], unit='deg')
    j, sep, _ = gpos.match_to_catalog_sky(cpos)
    m = sep.arcsec < match_arcsec
    # One to one: drop catalog stars claimed by two Gaia stars.
    values, counts = np.unique(j[m], return_counts=True)
    m &= ~np.isin(j, values[counts > 1])
    gi, ci = gidx[m], j[m]
    if gi.size < min_stars:
        return None
    east, north = gpos[m].spherical_offsets_to(cpos[ci])
    east, north = east.to(u.mas).value, north.to(u.mas).value
    perr = scale * np.sqrt(0.5 * (np.asarray(cat['x_error'], float)[ci]**2
                                  + np.asarray(cat['y_error'], float)[ci]**2))
    # The floor stands in for atmospheric jitter and WCS residuals, which
    # dwarf the formal centroid errors of bright stars.
    error = np.sqrt(perr**2 + gerr[gi]**2 + floor_mas**2)
    x, y = np.asarray(cat['x'], float)[ci], np.asarray(cat['y'], float)[ci]
    args = dict(mag=gaia['gmag'][gi], x=x, y=y)
    lin = dcr.colour_slopes(east, north, error, gaia['color'][gi], **args)
    quad = dcr.colour_slopes(east, north, error, gaia['color'][gi], quadratic=True, **args)
    held = gaia['held'][gi]
    lin_held = dcr.colour_slopes(east[held], north[held], error[held], gaia['color'][gi][held],
                                 mag=gaia['gmag'][gi][held], x=x[held], y=y[held])
    if not np.all(np.isfinite(lin['slope'])):
        return None
    tan_z, zen = dcr.refraction_geometry(jd, center.ra.deg, center.dec.deg)
    base = os.path.basename(image)
    parts = base.split('_')
    airmass = float(header.get('AIRMASS', np.nan))
    return dict(
        file=base, exposure='_'.join(parts[1:3]), band=str(header.get('FILTER', '?')).strip()[:1],
        mjd=mjd, ra=center.ra.deg, dec=center.dec.deg, airmass_header=airmass,
        tan_z_header=np.sqrt(airmass**2 - 1) if airmass >= 1 else np.nan,
        tan_z=float(tan_z), u_east=float(zen[0]), u_north=float(zen[1]),
        s_east=lin['slope'][0], s_north=lin['slope'][1], s_err=np.sqrt(lin['slope_cov'][0, 0]),
        s2_east=quad['slope2'][0], s2_north=quad['slope2'][1],
        s2_err=np.sqrt(quad['slope2_cov'][0, 0]),
        sh_east=lin_held['slope'][0], sh_north=lin_held['slope'][1],
        sh_err=np.sqrt(lin_held['slope_cov'][0, 0]),
        rchisq=lin['rchisq'], nstar=lin['nstar'], nclip=lin['nclip'],
        mean_color=lin['mean_color'], color_sd=float(np.std(gaia['color'][gi])),
        median_error=float(np.median(error)))


def measure(args):
    files = sorted(glob.glob(os.path.join(args.cutouts, '*_prometheus.fits')))
    files = files[args.start:args.stop]
    if os.path.exists(args.out):
        print('exists:', args.out)
        return
    gaia = load_gaia(args.gaia)
    rows = []
    for f in files:
        try:
            row = measure_cutout(f, gaia, floor_mas=args.floor)
        except Exception as exc:          # a bad cutout should not stop the batch
            print('failed', f, exc)
            continue
        if row is not None:
            rows.append(row)
    tmp = args.out + '.tmp'
    Table(rows=rows).write(tmp, format='fits', overwrite=True)
    os.replace(tmp, args.out)
    print(len(files), 'cutouts,', len(rows), 'measured ->', args.out)


# ---------------------------------------------------------------- summary

def combine_exposures(table):
    """Inverse-variance mean of the cutout slopes within each exposure."""
    out = []
    for key in np.unique(table['exposure']):
        t = table[table['exposure'] == key]
        row = dict(exposure=key, band=t['band'][0], mjd=float(np.mean(t['mjd'])),
                   ncut=len(t), nstar=int(np.sum(t['nstar'])),
                   tan_z=float(np.mean(t['tan_z'])), tan_z_header=float(np.mean(t['tan_z_header'])),
                   u_east=float(np.mean(t['u_east'])), u_north=float(np.mean(t['u_north'])))
        norm = np.hypot(row['u_east'], row['u_north'])
        row['u_east'] /= norm
        row['u_north'] /= norm
        for prefix in ('s', 's2', 'sh'):
            e, n, err = (np.asarray(t[prefix + suffix], float) for suffix in ('_east', '_north', '_err'))
            good = np.isfinite(e) & np.isfinite(n) & np.isfinite(err) & (err > 0)
            w = 1 / err[good]**2
            row[prefix + '_east'] = float(np.sum(w * e[good]) / np.sum(w)) if good.any() else np.nan
            row[prefix + '_north'] = float(np.sum(w * n[good]) / np.sum(w)) if good.any() else np.nan
            row[prefix + '_err'] = float(np.sqrt(1 / np.sum(w))) if good.any() else np.nan
        out.append(row)
    ex = Table(rows=out)
    for prefix in ('s', 's2', 'sh'):
        e, n = ex[prefix + '_east'], ex[prefix + '_north']
        ex[prefix + '_par'] = e * ex['u_east'] + n * ex['u_north']
        ex[prefix + '_perp'] = e * ex['u_north'] - n * ex['u_east']
    return ex


def fit_through_origin(x, y, err, intercept=False):
    """Weighted line fit with extra scatter so that chi2/dof = 1.

    Returns (coef, cov, extra_scatter, chi2/dof before extra scatter, n).
    """
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(err) & (err > 0)
    x, y, err = x[good], y[good], err[good]
    design = np.column_stack((x, np.ones_like(x))) if intercept else x[:, None]
    dof = len(x) - design.shape[1]
    if dof < 1:
        return np.full(design.shape[1], np.nan), None, np.nan, np.nan, len(x)

    def solve(extra):
        w = 1 / (err**2 + extra**2)
        a = design * np.sqrt(w)[:, None]
        cov = np.linalg.inv(a.T @ a)
        coef = cov @ (a.T @ (y * np.sqrt(w)))
        chi2 = np.sum(w * (y - design @ coef)**2) / dof
        return coef, cov, chi2

    coef, cov, chi2_raw = solve(0.0)
    extra = 0.0
    if chi2_raw > 1:
        lo, hi = 0.0, float(np.std(y)) * 3 + 1e-9
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if solve(mid)[2] > 1 else (lo, mid)
        extra = 0.5 * (lo + hi)
        coef, cov, _ = solve(extra)
    return coef, cov, extra, chi2_raw, len(x)


def ccd_name(filename):
    """CCD label from a cutout file name (last underscore field, e.g. N4)."""
    return os.path.basename(filename).replace('.fits', '').split('_')[-1]


def fit_with_ccd_terms(table, prefix='s'):
    """Joint fit of cutout slopes: s = k tan z u + C_ccd.

    C_ccd is a constant colour-slope vector (east, north) per CCD, for
    colour terms fixed to the focal plane (lateral colour in the optics;
    the Blanco mount is equatorial, so the focal plane keeps its sky
    orientation). Extra per-cutout scatter is added so chi2/dof = 1.
    Returns k, its error, the CCD names, C (nccd, 2), its errors, the raw
    chi2/dof, the extra scatter and the corrected slopes s - C_ccd.
    """
    names = sorted(set(ccd_name(f) for f in table['file']))
    idx = np.array([names.index(ccd_name(f)) for f in table['file']])
    n, nc = len(table), len(names)
    tz, ue, un = (np.asarray(table[c], float) for c in ('tan_z', 'u_east', 'u_north'))
    se, sn, err = (np.asarray(table[prefix + c], float) for c in ('_east', '_north', '_err'))
    design = np.zeros((2 * n, 1 + 2 * nc))
    design[:n, 0], design[n:, 0] = tz * ue, tz * un
    design[np.arange(n), 1 + idx] = 1
    design[n + np.arange(n), 1 + nc + idx] = 1
    y, e = np.concatenate((se, sn)), np.concatenate((err, err))
    ok = np.isfinite(y) & np.isfinite(e) & (e > 0)

    def solve(extra):
        w = 1 / np.sqrt(e[ok]**2 + extra**2)
        a = design[ok] * w[:, None]
        cov = np.linalg.pinv(a.T @ a)
        coef = cov @ (a.T @ (y[ok] * w))
        dof = max(np.count_nonzero(ok) - design.shape[1], 1)
        return coef, cov, np.sum(((y[ok] - design[ok] @ coef) * w)**2) / dof

    coef, cov, raw = solve(0.0)
    extra = 0.0
    if raw > 1:
        lo, hi = 0.0, 100.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if solve(mid)[2] > 1 else (lo, mid)
        extra = 0.5 * (lo + hi)
        coef, cov, _ = solve(extra)
    const = np.column_stack((coef[1:1 + nc], coef[1 + nc:]))
    const_err = np.sqrt(np.column_stack((np.diag(cov)[1:1 + nc], np.diag(cov)[1 + nc:])))
    corrected = np.column_stack((se, sn)) - const[idx]
    return dict(k=float(coef[0]), k_error=float(np.sqrt(cov[0, 0])), ccds=names, const=const,
                const_error=const_err, chi2_dof_raw=float(raw), extra_scatter=float(extra),
                corrected=corrected)


def expected_k_bprp():
    """Blackbody DCR slope (mas per mag BP-RP per unit tan z), as dcr_est.py.

    Edlen dry-air refractivity at 780 hPa and 10 C, photon-weighted over
    top-hat DECam g/r/i and Gaia BP/RP passbands; a rough guide only.
    """
    h, c, kb = 6.626e-34, 2.998e8, 1.381e-23

    def refractivity(lam_um):
        s2 = (1 / lam_um)**2
        n15 = 1e-8 * (8342.13 + 2406030 / (130 - s2) + 15997 / (38.9 - s2))
        return n15 * (780 / 1013.25) * (288.15 / 283.15)

    passbands = {'g': (398, 548), 'r': (562, 720), 'i': (699, 850), 'BP': (330, 680), 'RP': (630, 1050)}

    def band(name, temp):
        lo, hi = passbands[name]
        lam = np.linspace(lo, hi, 400) * 1e-9
        photons = lam / lam**5 / (np.exp(h * c / (lam * kb * temp)) - 1)
        return np.sum(photons * refractivity(lam * 1e6)) / np.sum(photons), -2.5 * np.log10(np.sum(photons))

    temps = [10000, 6000, 4500, 3800]
    bprp = np.array([band('BP', t)[1] - band('RP', t)[1] for t in temps])
    out = {}
    for name in ('g', 'r', 'i'):
        refr = np.array([band(name, t)[0] for t in temps]) * 206264.8e3
        out[name] = float(np.polyfit(bprp, refr, 1)[0])
    return out


def summary(args):
    table = vstack([Table.read(f) for f in args.slopes])
    os.makedirs(args.outdir, exist_ok=True)
    ex = combine_exposures(table)
    ex.write(os.path.join(args.outdir, 'dcr_exposures.fits'), overwrite=True)
    expect = expected_k_bprp()
    result = dict(ncutouts=len(table), nexposures=len(ex), expected_k1_bprp=expect, bands={})
    # Geometry check: computed tan z against the header airmass.
    dz = np.asarray(ex['tan_z'] - ex['tan_z_header'])
    result['tan_z_minus_header'] = dict(median=float(np.nanmedian(dz)),
                                        p05=float(np.nanpercentile(dz, 5)),
                                        p95=float(np.nanpercentile(dz, 95)))
    for band in ('g', 'r', 'i'):
        t = ex[ex['band'] == band]
        if len(t) < 3:
            continue
        x = np.asarray(t['tan_z'], float)
        entry = dict(nexp=len(t), tan_z_range=[float(np.min(x)), float(np.max(x))],
                     median_s_err=float(np.median(t['s_err'])))
        for label, prefix in (('k1', 's'), ('k1_heldout', 'sh'), ('k2', 's2')):
            par, perp, err = (np.asarray(t[prefix + s], float) for s in ('_par', '_perp', '_err'))
            coef, cov, extra, chi2, n = fit_through_origin(x, par, err)
            coef_i, cov_i, extra_i, _, _ = fit_through_origin(x, par, err, intercept=True)
            pcoef, pcov, pextra, _, _ = fit_through_origin(x, perp, err, intercept=True)
            entry[label] = dict(
                value=float(coef[0]), error=float(np.sqrt(cov[0, 0])), extra_scatter=float(extra),
                chi2_dof_raw=float(chi2), n=n,
                with_intercept=dict(slope=float(coef_i[0]), slope_error=float(np.sqrt(cov_i[0, 0])),
                                    intercept=float(coef_i[1]),
                                    intercept_error=float(np.sqrt(cov_i[1, 1]))),
                perpendicular=dict(slope=float(pcoef[0]), slope_error=float(np.sqrt(pcov[0, 0])),
                                   intercept=float(pcoef[1]),
                                   intercept_error=float(np.sqrt(pcov[1, 1]))))
        # Direction: angle of sign(k1) s against the zenith direction, for
        # well-measured slopes (k1 < 0 for BP-RP: red stars refract less).
        size = np.hypot(t['s_east'], t['s_north'])
        strong = np.asarray(size / t['s_err'] > 5)
        sign = np.sign(entry['k1']['value']) or 1.0
        dang = np.degrees(np.arctan2(sign * t['s_east'], sign * t['s_north'])
                          - np.arctan2(t['u_east'], t['u_north']))
        dang = (np.asarray(dang) + 180) % 360 - 180
        entry['direction'] = dict(nstrong=int(strong.sum()),
                                  median_angle_diff=float(np.median(dang[strong])) if strong.any() else np.nan,
                                  mad_angle_diff=float(1.4826 * np.median(np.abs(dang[strong] - np.median(dang[strong]))))
                                  if strong.any() else np.nan,
                                  parallactic_range=float(np.ptp(np.degrees(np.arctan2(t['u_east'], t['u_north'])))))
        cut = table[table['band'] == band]
        for label, prefix in (('k1_ccd', 's'), ('k1_ccd_heldout', 'sh'), ('k2_ccd', 's2')):
            fit = fit_with_ccd_terms(cut, prefix)
            entry[label] = dict(value=fit['k'], error=fit['k_error'], chi2_dof_raw=fit['chi2_dof_raw'],
                                extra_scatter=fit['extra_scatter'], nccd=len(fit['ccds']),
                                ncut=len(cut))
            if prefix == 's':
                entry['ccd_terms'] = {name: dict(east=float(c[0]), north=float(c[1]),
                                                 east_error=float(ce[0]), north_error=float(ce[1]),
                                                 ncut=int(sum(ccd_name(f) == name for f in cut['file'])))
                                      for name, c, ce in zip(fit['ccds'], fit['const'], fit['const_error'])}
        result['bands'][band] = entry
    with open(os.path.join(args.outdir, 'dcr_summary.json'), 'w') as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1))
    plot(ex, result, os.path.join(args.outdir, 'dcr_gaia_residuals.png'))
    plot_ccd(table, result, os.path.join(args.outdir, 'dcr_gaia_residuals_ccd.png'))


def plot(ex, result, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bands = [b for b in ('g', 'r', 'i') if b in result['bands']]
    fig, axes = plt.subplots(3, len(bands), figsize=(4.2 * len(bands), 10), squeeze=False)
    for col, band in enumerate(bands):
        t = ex[ex['band'] == band]
        fit = result['bands'][band]['k1']
        x = np.linspace(0, max(1.0, float(np.max(t['tan_z'])) * 1.05), 10)
        ax = axes[0, col]
        ax.errorbar(t['tan_z'], t['s_par'], t['s_err'], fmt='.', ms=3, alpha=0.6)
        ax.plot(x, fit['value'] * x, 'k-', label=f"fit k1 = {fit['value']:.1f} ± {fit['error']:.1f}")
        ax.plot(x, result['expected_k1_bprp'][band] * x, 'r--',
                label=f"blackbody {result['expected_k1_bprp'][band]:.1f}")
        ax.axhline(0, color='0.7', lw=0.5)
        ax.set(title=f'{band}: slope along zenith', xlabel='tan z', ylabel='mas / mag (BP-RP)')
        ax.legend(fontsize=8)
        ax = axes[1, col]
        ax.errorbar(t['tan_z'], t['s_perp'], t['s_err'], fmt='.', ms=3, alpha=0.6, color='C1')
        ax.axhline(0, color='k', lw=0.5)
        ax.set(title=f'{band}: slope perpendicular', xlabel='tan z', ylabel='mas / mag')
        ax = axes[2, col]
        q = np.degrees(np.arctan2(t['u_east'], t['u_north']))
        sign = np.sign(fit['value']) or 1.0
        a = np.degrees(np.arctan2(sign * t['s_east'], sign * t['s_north']))
        strong = np.asarray(np.hypot(t['s_east'], t['s_north']) / t['s_err'] > 5)
        ax.plot(q[~strong], a[~strong], '.', color='0.7', ms=3)
        ax.plot(q[strong], a[strong], '.', ms=4)
        ax.plot([-180, 180], [-180, 180], 'k-', lw=0.5)
        ax.set(title=f'{band}: direction of sign(k1)·s (|s| > 5σ coloured)', xlabel='parallactic angle (deg)',
               ylabel='slope position angle (deg)', xlim=(-180, 180), ylim=(-180, 180))
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def plot_ccd(table, result, path):
    """Cutout slopes after removing the per-CCD constants, against the model."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bands = [b for b in ('g', 'r', 'i') if b in result['bands']]
    fig, axes = plt.subplots(3, len(bands), figsize=(4.2 * len(bands), 10), squeeze=False)
    for col, band in enumerate(bands):
        t = table[table['band'] == band]
        fit = fit_with_ccd_terms(t)
        ue, un, tz = (np.asarray(t[c], float) for c in ('u_east', 'u_north', 'tan_z'))
        se, sn = fit['corrected'].T
        par, perp = se * ue + sn * un, se * un - sn * ue
        err = np.hypot(np.asarray(t['s_err'], float), fit['extra_scatter'])
        x = np.linspace(0, max(1.0, tz.max() * 1.05), 10)
        bins = np.linspace(tz.min(), tz.max(), 8)
        which = np.digitize(tz, bins[1:-1])
        centers = [tz[which == b].mean() for b in range(len(bins) - 1) if np.any(which == b)]
        for row, values, label in ((0, par, 'along zenith'), (1, perp, 'perpendicular')):
            ax = axes[row, col]
            ax.errorbar(tz, values, err, fmt='.', ms=2, alpha=0.25, color='0.5')
            w = 1 / err**2
            means = [np.sum((w * values)[which == b]) / np.sum(w[which == b])
                     for b in range(len(bins) - 1) if np.any(which == b)]
            ax.plot(centers, means, 'o', color='C0' if row == 0 else 'C1', label='binned')
            if row == 0:
                ax.plot(x, fit['k'] * x, 'k-', label=f"k1 = {fit['k']:.1f} ± {fit['k_error']:.1f}")
                ax.plot(x, result['expected_k1_bprp'][band] * x, 'r--',
                        label=f"blackbody {result['expected_k1_bprp'][band]:.1f}")
            ax.axhline(0, color='k', lw=0.5)
            ax.set(title=f'{band}: slope {label}, CCD terms removed', xlabel='tan z',
                   ylabel='mas / mag (BP-RP)')
            ax.legend(fontsize=8)
        ax = axes[2, col]
        names = fit['ccds']
        c, ce = fit['const'], fit['const_error']
        ax.errorbar(np.arange(len(names)), c[:, 0], ce[:, 0], fmt='o', label='east')
        ax.errorbar(np.arange(len(names)) + 0.2, c[:, 1], ce[:, 1], fmt='s', label='north')
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=7)
        ax.axhline(0, color='k', lw=0.5)
        ax.set(title=f'{band}: per-CCD colour term', ylabel='mas / mag')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='step', required=True)
    m = sub.add_parser('measure')
    m.add_argument('--cutouts', required=True)
    m.add_argument('--gaia', required=True)
    m.add_argument('--out', required=True)
    m.add_argument('--start', type=int, default=0)
    m.add_argument('--stop', type=int, default=None)
    m.add_argument('--floor', type=float, default=20.0, help='error floor (mas)')
    s = sub.add_parser('summary')
    s.add_argument('slopes', nargs='+')
    s.add_argument('--outdir', required=True)
    args = parser.parse_args(argv)
    measure(args) if args.step == 'measure' else summary(args)


if __name__ == '__main__':
    main()
