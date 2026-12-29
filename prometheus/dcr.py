"""Differential chromatic refraction (DCR) for forced astrometry.

Within one filter, the atmosphere moves a source toward the zenith by an
amount that depends on its spectrum. Each exposure's WCS absorbs the shift
for its reference stars' colours, leaving, for a source of colour c,

    shift = [k1_b (c - c0) + k2_b (c - c0)^2] tan z  along u  (+ t_j)

where b is the band, z the zenith distance, u the unit vector toward the
zenith in (east, north), and t_j an optional per-exposure translation that
absorbs the difference between c0 and the colour mix of that exposure's WCS
reference stars. Shifts are in mas, with k in mas per magnitude per unit
tan z.

fit_dcr measures k (and t) from the per-visit centroids that forced()
records ('visit_ra', 'visit_dec' and the centroid covariances), solving for
every star's position and proper motion at the same time. The per-star
track parameters are eliminated exactly (Schur complement), so the tracks
cannot absorb part of the signal, and the result is the joint
least-squares solution.

See DCR_PLAN.md for the scheme and its validation plan.
"""
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

# CTIO Blanco 4 m (DECam): latitude, east longitude (deg).
CTIO = (-30.16606, -70.81489)

_SKY_COVARIANCE = ('cov_east_east', 'cov_east_north', 'cov_north_north')
_CHI2_2_MEDIAN = 2 * np.log(2)


def refraction_geometry(jd, ra, dec, site=CTIO, hour_angle=None):
    """Return (tan_z, u) for sources at (ra, dec) observed at jd (UTC).

    tan_z is the tangent of the zenith distance and u (n, 2) the unit vector
    toward the zenith in (east, north). The hour angle comes from the mean
    sidereal time (good to a fraction of a degree; precession and UT1-UTC
    are ignored, which is negligible here) unless hour_angle (deg) is given,
    e.g. from the exposure header. Sources below the horizon get NaN.
    """
    jd = np.asarray(jd, dtype=float)
    ra, dec = np.asarray(ra, dtype=float), np.asarray(dec, dtype=float)
    lat, lon = site
    if hour_angle is None:
        gmst = 280.46061837 + 360.98564736629 * (jd - 2451545.0)
        hour_angle = gmst + lon - ra
    h = np.deg2rad(np.asarray(hour_angle, dtype=float))
    phi, delta = np.deg2rad(lat), np.deg2rad(dec)
    cos_z = np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.cos(h)
    with np.errstate(invalid='ignore', divide='ignore'):
        tan_z = np.where(cos_z > 0, np.sqrt(np.clip(1 - cos_z**2, 0, None)) / cos_z, np.nan)
    q = np.arctan2(np.sin(h), np.tan(phi) * np.cos(delta) - np.sin(delta) * np.cos(h))
    zenith = np.stack(np.broadcast_arrays(np.sin(q), np.cos(q)), axis=-1)
    return tan_z, zenith


def dcr_shift(color, tan_z, zenith, k1, k2=0.0, c0=0.0):
    """DCR shift in mas (east, north): [k1 dc + k2 dc^2] tan z along the zenith."""
    dc = np.asarray(color, dtype=float) - c0
    size = (np.asarray(k1) * dc + np.asarray(k2) * dc**2) * np.asarray(tan_z)
    return size[..., None] * np.asarray(zenith)


def _per_band(value, band, name):
    """Look up a per-band DCR coefficient.

    Parameters
    ----------
    value : float or dict
        A single coefficient used for every band, or a dict keyed by band
        name. A dict is searched for the full band name, then its first
        token (``'r'`` for ``'r_DECam'``), then the key ``'all'``.
    band : str
        Band (filter) name of the exposure.
    name : str
        Name of the coefficient, used only in the error message.

    Returns
    -------
    float
        The coefficient for this band.

    Raises
    ------
    KeyError
        If ``value`` is a dict with no entry that matches ``band``.
    """
    if not isinstance(value, dict):
        return float(value)
    for key in (band, band.split('_')[0], 'all'):
        if key in value:
            return float(value[key])
    raise KeyError(f'dcr {name} has no entry for band {band!r}')


def visit_shifts(correction, objindex, imindex, jd, ra, dec, bands, ccds=None):
    """Per-visit apparent shift of each source from DCR and related terms.

    Parameters
    ----------
    correction : dict
        The dict passed to ``forced(dcr=...)``, with keys:

        ``'k1'`` : float or dict
            Linear coefficient in mas per unit color per unit tan z, or a
            dict of them keyed by band (see Notes).
        ``'k2'`` : float or dict, optional
            Quadratic coefficient in the same form (default 0).
        ``'color'`` : array_like of float
            Color of each master source, in the same order as the master
            catalog. NaN where unknown: such sources get no color shift.
        ``'c0'`` : float
            Reference color, at which the shift is zero.
        ``'ccd_terms'`` : dict, optional
            Constant color slopes per CCD, ``{(band, ccd): (east, north)}``
            in mas per unit color, as fitted by ``fit_dcr(ccds=...)``. Use
            band ``'all'`` when they were fitted without bands.
        ``'translations'`` : array_like, shape (nexp, 2), optional
            Per-exposure shift (east, north) in mas, for example
            ``fit_dcr()['translation']``.
        ``'site'`` : optional
            Observatory location passed to `refraction_geometry`
            (default CTIO).
        ``'hour_angle'`` : array_like, shape (nexp,), optional
            Hour angle of each exposure in degrees, passed to
            `refraction_geometry` instead of computing it from the time.
    objindex : array_like of int, shape (n,)
        Index of each visit's source in the master catalog.
    imindex : array_like of int, shape (n,)
        Index of each visit's exposure.
    jd : array_like of float, shape (n,)
        Julian date of each visit.
    ra, dec : array_like of float, shape (n,)
        Sky position of each visit's source in degrees.
    bands : sequence of str, length nexp
        Band (filter) name of each exposure.
    ccds : sequence of str, length nexp, optional
        CCD label of each exposure. Required when ``ccd_terms`` is given.

    Returns
    -------
    numpy.ndarray, shape (n, 2)
        Shift (east, north) in mas: the apparent position minus the true
        one, with the same sign convention as `dcr_shift`.

    Raises
    ------
    ValueError
        If ``c0`` is missing, ``ccd_terms`` is given without a CCD label for
        every exposure, or ``translations`` has the wrong shape.
    KeyError
        If a per-band coefficient dict has no entry for an exposure's band.

    Notes
    -----
    A per-band dict is searched for the full band name, then its first
    token, then ``'all'``. The CCD terms are looked up the same way, with
    the band part of the key.
    """
    objindex = np.asarray(objindex, dtype=int)
    imindex = np.asarray(imindex, dtype=int)
    color = np.asarray(correction['color'], dtype=float)
    if 'c0' not in correction:
        raise ValueError('dcr needs a reference color c0')
    c0 = float(correction['c0'])
    nexp = len(bands)
    k1 = np.array([_per_band(correction['k1'], str(b), 'k1') for b in bands])
    k2 = np.array([_per_band(correction.get('k2', 0.0), str(b), 'k2') for b in bands])
    hour_angle = correction.get('hour_angle')
    if hour_angle is not None:
        hour_angle = np.asarray(hour_angle, dtype=float)[imindex]
    tan_z, zenith = refraction_geometry(jd, ra, dec, correction.get('site', CTIO), hour_angle)
    # Color offset from the reference; unknown colors or zenith angles get no shift.
    dc = color[objindex] - c0
    known = np.isfinite(dc) & np.isfinite(tan_z)
    dc = np.where(known, dc, 0.0)
    shift = dcr_shift(dc, np.where(known, tan_z, 0.0), np.nan_to_num(zenith),
                      k1[imindex], k2[imindex], c0=0.0)
    terms = correction.get('ccd_terms')
    if terms:
        if ccds is None or len(ccds) < nexp:
            raise ValueError('dcr ccd_terms need a CCD label for every exposure')
        table = {(str(b), str(c)): np.asarray(v, dtype=float) for (b, c), v in terms.items()}
        # One (east, north) color slope per exposure, from its band and CCD.
        per_exp = np.zeros((nexp, 2))
        for j, (b, c) in enumerate(zip(bands, ccds)):
            for key in ((str(b), str(c)), (str(b).split('_')[0], str(c)), ('all', str(c))):
                if key in table:
                    per_exp[j] = table[key]
                    break
        shift = shift + per_exp[imindex] * dc[:, None]
    translations = correction.get('translations')
    if translations is not None:
        translations = np.asarray(translations, dtype=float)
        if translations.shape != (nexp, 2):
            raise ValueError('dcr translations must have shape (number of exposures, 2)')
        shift = shift + np.nan_to_num(translations)[imindex]
    return shift


def _covariances(meastab, floor_mas):
    cov = np.empty((len(meastab), 2, 2))
    cov[:, 0, 0] = meastab['cov_east_east']
    cov[:, 0, 1] = cov[:, 1, 0] = meastab['cov_east_north']
    cov[:, 1, 1] = meastab['cov_north_north']
    xx, xy, yy = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    with np.errstate(invalid='ignore'):
        good = (np.isfinite(xx) & np.isfinite(xy) & np.isfinite(yy) & (xx > 0) & (yy > 0)
                & (xy * xy < 0.999999 * xx * yy))
    if floor_mas > 0:
        cov = cov + floor_mas**2 * np.eye(2)
    return cov, good


def fit_dcr(objects, measurements, color, *, bands=None, refepoch_jd=None, select=None,
            fit_translation=True, quadratic=False, c0=None, floor_mas=0.0, clip=5.0,
            min_visits=4, fitpm=True, site=CTIO, hour_angle=None, chunk=2000,
            ccds=None, fixed_ccd_terms=None):
    """Fit global DCR coefficients from forced() per-visit centroids.

    Parameters
    ----------
    objects, measurements : Table
       forced() outputs, run with centroid weighting. measurements needs
       'visit_ra', 'visit_dec', 'jd', 'imindex', 'objindex', 'npix' and the
       sky centroid covariances; objects needs 'cenra', 'cendec'.
    color : array
       Colour per source (row of objects), NaN where unknown; e.g. Gaia
       BP-RP or Prometheus g-i. Fit and apply k in the same colour.
    bands : sequence, optional
       Band label per exposure (indexed by 'imindex'); one band if None.
    refepoch_jd : float, optional
       Reference epoch; defaults to objects.meta['refepoch_jd'].
    select : bool array, optional
       Sources to use (e.g. astrom_flag == 0, high S/N, isolated).
    fit_translation : bool
       Fit a translation per exposure. Its constant and linear-in-time
       parts are degenerate with the mean position and motion of the
       stars; the minimum-norm solution fixes that gauge.
    quadratic : bool
       Also fit a (c - c0)^2 term per band.
    c0 : float, optional
       Reference colour; the median colour of the selected sources if None.
    floor_mas : float
       Per-visit error added in quadrature to the centroid covariances.
    clip : float or None
       Reject visits beyond this many sigma (2-D, robustly scaled), up to
       five rounds.
    min_visits : int
       Minimum visits per source (after clipping) to keep it.
    fitpm : bool
       Fit a linear proper motion for each source.
    site, hour_angle
       Passed to refraction_geometry; hour_angle (deg) per measurement row.
    chunk : int
       Sources per block in the Schur-complement sum (bounds memory).
    ccds : sequence, optional
       CCD label per exposure (indexed by 'imindex'). If given, also fit a
       constant colour slope (east, north; mas per unit colour) for each
       (band, CCD): colour terms fixed to the focal plane, such as lateral
       colour in the optics, which do not scale with tan z. Adding the same
       vector to every group is degenerate with shifting each star by that
       vector times its colour, so the fitted terms are relative: their
       unweighted mean over groups is zero. Each group needs a range of
       tan z and parallactic angle to be told apart from k1.
    fixed_ccd_terms : dict, optional
       {(band, ccd): (east, north)} colour slopes (mas per unit colour)
       measured elsewhere, e.g. against Gaia with
       validation/dcr_gaia_residuals.py. They are removed from the offsets
       (as term * (color - c0)) before fitting, and those groups are not
       fitted; needs ccds. Groups not in the dict are fitted if ccds is
       given.

    Returns
    -------
    dict with
       'bands', 'k1', 'k1_err', 'k2', 'k2_err' (per band; k2 zero unless
       quadratic), 'c0', 'ccd_groups' (fitted (band, ccd) pairs), 'ccd_terms'
       and 'ccd_terms_err' ((ngroup, 2) mas per unit colour; empty without
       ccds), 'ccd_fixed' (the fixed groups used), 'translation' and 'translation_err' (per exposure,
       (east, north) mas; None without fit_translation), 'rchisq', 'ndof',
       'nstars', 'nvisits', 'nclip', 'cov' (parameter covariance, scaled by
       rchisq when that exceeds 1), 'rows' (measurement rows used), and per
       used visit: 'dcolor', 'tan_z', 'zenith', 'band_index', and the
       residual from the fitted track and translation with the DCR signal
       left in, projected on the zenith ('parallel') and across it
       ('perpendicular'), for diagnostic plots.
    """
    meas = measurements
    nobj = len(objects)
    color = np.asarray(color, dtype=float)
    if color.shape != (nobj,):
        raise ValueError('color must have one value per source')
    nexp = int(np.max(meas['imindex'])) + 1 if len(meas) else 0
    if bands is None:
        bands = ['all'] * nexp
    bands = [str(b) for b in bands]
    if len(bands) < nexp:
        raise ValueError('bands must give a band for every exposure')
    band_names = sorted(set(bands[j] for j in np.unique(meas['imindex'])))
    band_of_exp = np.array([band_names.index(b) if b in band_names else -1 for b in bands])
    fixed_ccd_terms = {} if fixed_ccd_terms is None else {
        (str(b), str(c)): np.asarray(v, dtype=float) for (b, c), v in fixed_ccd_terms.items()}
    if fixed_ccd_terms and ccds is None:
        raise ValueError('fixed_ccd_terms needs ccds')
    if ccds is not None:
        ccds = [str(c) for c in ccds]
        if len(ccds) < nexp:
            raise ValueError('ccds must give a CCD for every exposure')
        present = sorted(set((bands[j], ccds[j]) for j in np.unique(meas['imindex'])))
        ccd_groups = [g for g in present if g not in fixed_ccd_terms]
        group_of_exp = np.array([ccd_groups.index((bands[j], ccds[j]))
                                 if (bands[j], ccds[j]) in ccd_groups else -1
                                 for j in range(nexp)])
        fixed_of_exp = np.array([fixed_ccd_terms.get((bands[j], ccds[j]), np.zeros(2))
                                 for j in range(nexp)])
    else:
        ccd_groups = []
        group_of_exp = np.full(nexp, -1)
        fixed_of_exp = np.zeros((nexp, 2))
    if refepoch_jd is None:
        refepoch_jd = objects.meta.get('refepoch_jd')
        if refepoch_jd is None:
            raise ValueError('refepoch_jd is not given and not in objects.meta')
    if not set(_SKY_COVARIANCE + ('visit_ra', 'visit_dec')).issubset(meas.colnames):
        raise ValueError('measurements lack visit centroids or sky covariances; '
                         'rerun forced() with centroid weighting')

    owner = np.asarray(meas['objindex'])
    cov, good_cov = _covariances(meas, floor_mas)
    usable = ((np.asarray(meas['npix']) > 0) & np.isfinite(meas['visit_ra'])
              & np.isfinite(meas['visit_dec']) & good_cov & np.isfinite(color[owner]))
    if select is not None:
        usable &= np.asarray(select, dtype=bool)[owner]
    rows = np.flatnonzero(usable)
    if c0 is None:
        stars = np.unique(owner[rows])
        c0 = float(np.median(color[stars])) if stars.size else 0.0

    tan_z_all, zenith_all = refraction_geometry(
        meas['jd'][rows], meas['visit_ra'][rows], meas['visit_dec'][rows], site,
        None if hour_angle is None else np.asarray(hour_angle)[rows])
    keep = np.isfinite(tan_z_all)
    rows, tan_z_all, zenith_all = rows[keep], tan_z_all[keep], zenith_all[keep]

    origin = SkyCoord(objects['cenra'], objects['cendec'], unit='deg')
    visit = SkyCoord(meas['visit_ra'][rows], meas['visit_dec'][rows], unit='deg')
    east, north = origin[owner[rows]].spherical_offsets_to(visit)
    offsets_all = np.column_stack((east.mas, north.mas))
    years_all = (np.asarray(meas['jd'][rows]) - refepoch_jd) / 365.25
    dcolor_all = color[owner[rows]] - c0
    exp_all = np.asarray(meas['imindex'][rows])
    band_all = band_of_exp[exp_all]
    group_all = group_of_exp[exp_all]
    # Remove the fixed CCD colour terms up front.
    offsets_all = offsets_all - fixed_of_exp[exp_all] * dcolor_all[:, None]

    nb = len(band_names)
    ntrack = 4 if fitpm else 2
    kcols = np.arange(nb)
    k2cols = nb + np.arange(nb) if quadratic else None
    gstart = nb * (2 if quadratic else 1)
    ngroup = len(ccd_groups)
    # Model columns: k1, [k2], CCD terms (2 per group), then translations.
    tstart = gstart + 2 * ngroup
    nparam = tstart + (2 * nexp if fit_translation else 0)
    model = dict(kcols=kcols, k2cols=k2cols, gstart=gstart, tstart=tstart,
                 fit_translation=fit_translation)

    active = np.ones(rows.size, dtype=bool)
    nclip = 0
    for _round in range(6):
        result = _solve(offsets_all[active], years_all[active], cov[rows[active]],
                        owner[rows[active]], dcolor_all[active], tan_z_all[active],
                        zenith_all[active], band_all[active], exp_all[active],
                        group_all[active], model, nparam, ntrack, min_visits, chunk)
        if result is None:
            raise ValueError('Too few usable visits to fit DCR')
        if clip is None or _round == 5:
            break
        theta, tracks, star_index, visit_keep = result[:4]
        # Distances for every candidate visit of the stars that were fitted.
        cand = np.isin(owner[rows], star_index)
        resid = _residuals(offsets_all, years_all, owner[rows], dcolor_all, tan_z_all,
                           zenith_all, band_all, exp_all, group_all, theta, tracks,
                           star_index, model, ntrack)
        d2 = np.full(rows.size, np.inf)
        w = np.linalg.inv(cov[rows[cand]])
        d2[cand] = np.einsum('ni,nij,nj->n', resid[cand], w, resid[cand])
        used = active & cand
        scale = max(np.median(d2[used]) / _CHI2_2_MEDIAN, 1.0)
        new_active = cand & (d2 / scale <= clip**2)
        if np.array_equal(new_active, active):
            break
        active = new_active
    theta, tracks, star_index, visit_keep, normal_inv, chi2, ndof, rank = result
    used_rows_local = np.flatnonzero(active)[visit_keep]
    nclip = int(np.count_nonzero(np.isin(owner[rows], star_index)) - used_rows_local.size)
    rchisq = chi2 / ndof if ndof > 0 else np.nan
    param_cov = normal_inv * max(rchisq, 1.0) if np.isfinite(rchisq) else normal_inv
    err = np.sqrt(np.clip(np.diag(param_cov), 0, None))

    # Diagnostic residuals with the DCR signal left in.
    sel = used_rows_local
    theta_no_dcr = theta.copy()
    theta_no_dcr[:tstart] = 0.0
    resid = _residuals(offsets_all[sel], years_all[sel], owner[rows][sel], dcolor_all[sel],
                       tan_z_all[sel], zenith_all[sel], band_all[sel], exp_all[sel],
                       group_all[sel], theta_no_dcr, tracks, star_index, model, ntrack)
    zen = zenith_all[sel]
    across = np.column_stack((zen[:, 1], -zen[:, 0]))
    out = dict(
        bands=band_names, c0=c0,
        k1=theta[kcols], k1_err=err[kcols],
        k2=theta[k2cols] if quadratic else np.zeros(nb),
        k2_err=err[k2cols] if quadratic else np.zeros(nb),
        translation=None, translation_err=None,
        ccd_groups=ccd_groups,
        ccd_terms=theta[gstart:tstart].reshape(ngroup, 2),
        ccd_terms_err=err[gstart:tstart].reshape(ngroup, 2),
        ccd_fixed=sorted(fixed_ccd_terms),
        rchisq=rchisq, ndof=int(ndof), rank=int(rank), cov=param_cov,
        nstars=int(star_index.size), nvisits=int(sel.size), nclip=nclip,
        rows=rows[sel], dcolor=dcolor_all[sel], tan_z=tan_z_all[sel], zenith=zen,
        band_index=band_all[sel],
        parallel=np.einsum('ni,ni->n', resid, zen),
        perpendicular=np.einsum('ni,ni->n', resid, across),
    )
    if fit_translation:
        out['translation'] = theta[tstart:].reshape(nexp, 2)
        out['translation_err'] = err[tstart:].reshape(nexp, 2)
    return out


def _global_design(dcolor, tan_z, zenith, band, exposure, group, model):
    """Per-visit (2 x m) design for the global parameters and its column indices.

    Visits whose CCD group is -1 (no group, or a fixed one) get zero CCD
    columns pointed at column 0, which contributes nothing.
    """
    kcols, k2cols, tstart = model['kcols'], model['k2cols'], model['tstart']
    n = dcolor.size
    blocks, cols = [], []
    blocks.append((dcolor * tan_z)[:, None] * zenith)
    cols.append(kcols[band])
    if k2cols is not None:
        blocks.append((dcolor**2 * tan_z)[:, None] * zenith)
        cols.append(k2cols[band])
    if tstart > model['gstart']:
        grouped = group >= 0
        gcol = model['gstart'] + 2 * np.where(grouped, group, 0)
        on = np.where(grouped, dcolor, 0.0)
        blocks.append(np.column_stack((on, np.zeros(n))))
        cols.append(gcol)
        blocks.append(np.column_stack((np.zeros(n), on)))
        cols.append(gcol + 1)
    if model['fit_translation']:
        blocks.append(np.tile([1.0, 0.0], (n, 1)))
        cols.append(tstart + 2 * exposure)
        blocks.append(np.tile([0.0, 1.0], (n, 1)))
        cols.append(tstart + 2 * exposure + 1)
    design = np.stack(blocks, axis=-1)          # (n, 2, m)
    return design, np.stack(cols, axis=-1)      # (n, m)


def _track_design(years, ntrack):
    n = years.size
    design = np.zeros((n, 2, ntrack))
    design[:, 0, 0] = design[:, 1, 1] = 1.0
    if ntrack == 4:
        design[:, 0, 2] = design[:, 1, 3] = years
    return design


def _solve(offsets, years, cov, owner, dcolor, tan_z, zenith, band, exposure, group, model,
           nparam, ntrack, min_visits, chunk):
    counts = np.bincount(owner)
    keep = counts[owner] >= min_visits
    if ntrack == 4:
        # A motion needs at least two distinct epochs.
        span = np.zeros(counts.size)
        lo = np.full(counts.size, np.inf)
        hi = np.full(counts.size, -np.inf)
        np.minimum.at(lo, owner, years)
        np.maximum.at(hi, owner, years)
        span = hi - lo
        keep &= span[owner] > 0
    if not np.any(keep):
        return None
    offsets, years, cov, owner = offsets[keep], years[keep], cov[keep], owner[keep]
    dcolor, tan_z, zenith, band, exposure, group = (
        dcolor[keep], tan_z[keep], zenith[keep], band[keep], exposure[keep], group[keep])
    visit_keep = np.flatnonzero(keep)
    star_index, local = np.unique(owner, return_inverse=True)
    ns = star_index.size
    weight = np.linalg.inv(cov)
    track = _track_design(years, ntrack)                      # (n, 2, 4)
    design, cols = _global_design(dcolor, tan_z, zenith, band, exposure, group,
                                  model)                      # (n, 2, m), (n, m)
    tw = np.einsum('nka,nkl->nal', track, weight)            # B^T W
    gw = np.einsum('nka,nkl->nal', design, weight)           # G^T W

    track_normal = np.zeros((ns, ntrack, ntrack))
    np.add.at(track_normal, local, np.einsum('nal,nlb->nab', tw, track))
    track_rhs = np.zeros((ns, ntrack))
    np.add.at(track_rhs, local, np.einsum('nal,nl->na', tw, offsets))

    normal = np.zeros((nparam, nparam))
    np.add.at(normal, (cols[:, :, None], cols[:, None, :]),
              np.einsum('nal,nlb->nab', gw, design))
    rhs = np.zeros(nparam)
    np.add.at(rhs, cols, np.einsum('nal,nl->na', gw, offsets))

    cross_visit = np.einsum('nal,nlm->nam', tw, design)       # B^T W G, (n, 4, m)
    try:
        track_inv = np.linalg.inv(track_normal)
    except np.linalg.LinAlgError:
        track_inv = np.linalg.pinv(track_normal)
    order = np.argsort(local, kind='stable')
    bounds = np.searchsorted(local[order], np.arange(0, ns + chunk, chunk))
    for c, start in enumerate(range(0, ns, chunk)):
        stop = min(start + chunk, ns)
        idx = order[bounds[c]:bounds[c + 1]]
        cross = np.zeros((stop - start, ntrack, nparam))
        np.add.at(cross, (local[idx][:, None, None] - start,
                          np.arange(ntrack)[None, :, None], cols[idx][:, None, :]),
                  cross_visit[idx])
        solved = np.einsum('sab,sbp->sap', track_inv[start:stop], cross)
        flat_cross = cross.reshape(-1, nparam)
        normal -= flat_cross.T @ solved.reshape(-1, nparam)
        rhs -= np.einsum('sap,sa->p', cross,
                         np.einsum('sab,sb->sa', track_inv[start:stop], track_rhs[start:stop]))
    normal = 0.5 * (normal + normal.T)
    normal_inv = np.linalg.pinv(normal, rcond=1e-10, hermitian=True)
    theta = normal_inv @ rhs
    rank = np.linalg.matrix_rank(normal, tol=1e-10 * np.max(np.abs(np.diag(normal))))

    # Back-substitute the tracks: p = N^-1 (b - M theta).
    projected = np.zeros((ns, ntrack))
    np.add.at(projected, local, np.einsum('nam,nm->na', cross_visit, theta[cols]))
    tracks = np.einsum('sab,sb->sa', track_inv, track_rhs - projected)
    resid = offsets - np.einsum('nka,na->nk', track, tracks[local]) \
        - np.einsum('nkm,nm->nk', design, theta[cols])
    chi2 = float(np.einsum('ni,nij,nj->', resid, weight, resid))
    ndof = 2 * offsets.shape[0] - ntrack * ns - rank
    return theta, tracks, star_index, visit_keep, normal_inv, chi2, ndof, rank


def _residuals(offsets, years, owner, dcolor, tan_z, zenith, band, exposure, group, theta,
               tracks, star_index, model, ntrack):
    """Offsets minus fitted track and global model; NaN for sources not fitted."""
    pos = np.searchsorted(star_index, owner)
    pos = np.clip(pos, 0, max(star_index.size - 1, 0))
    known = star_index.size > 0
    fitted = known & (star_index[pos] == owner) if known else np.zeros(owner.size, bool)
    track = _track_design(years, ntrack)
    design, cols = _global_design(dcolor, tan_z, zenith, band, exposure, group, model)
    resid = offsets - np.einsum('nka,na->nk', track, tracks[pos]) \
        - np.einsum('nkm,nm->nk', design, theta[cols])
    resid[~fitted] = np.nan
    return resid


def colour_slopes(east, north, error, color, mag=None, x=None, y=None, *,
                  quadratic=False, clip=4.0, maxiter=5):
    """Colour slope of astrometric residuals in one exposure (or chip).

    east, north are residuals (mas) of measured minus reference positions,
    error their per-axis uncertainty (mas). Each axis is fit by weighted
    least squares as

        r = a + b x + c y + s (color - <color>) [+ s2 (color - <color>)^2]
            [+ m (mag - <mag>)]

    so a constant shift, a linear field term (x, y, if given) and a
    magnitude term (if mag is given) are absorbed, leaving the colour slope
    s = (s_east, s_north) in mas per mag. DCR predicts s = k1 tan z u. Stars
    more than clip sigma (2-D, after rescaling by the fit's reduced
    chi-square) from the fit are rejected and the fit repeated.

    Returns a dict: slope (2,), slope_cov (2, 2), slope2 (2,) and
    slope2_cov (NaN unless quadratic), rchisq, nstar, nclip, mean_color.
    Errors are scaled up by sqrt(rchisq) when it exceeds one.
    """
    east, north = np.asarray(east, float), np.asarray(north, float)
    error = np.broadcast_to(np.asarray(error, float), east.shape)
    color = np.asarray(color, float)
    good = (np.isfinite(east) & np.isfinite(north) & np.isfinite(error) & (error > 0)
            & np.isfinite(color))
    extra = [np.asarray(v, float) for v in (x, y, mag) if v is not None]
    for v in extra:
        good &= np.isfinite(v)
    result = dict(slope=np.full(2, np.nan), slope_cov=np.full((2, 2), np.nan),
                  slope2=np.full(2, np.nan), slope2_cov=np.full((2, 2), np.nan),
                  rchisq=np.nan, nstar=0, nclip=0, mean_color=np.nan)
    keep = good.copy()
    for _ in range(maxiter):
        n = np.count_nonzero(keep)
        dc = color - np.mean(color[keep]) if n else color
        columns = [np.ones_like(color), dc]
        if quadratic:
            columns.append(dc**2)
        for v in extra:
            columns.append((v - np.mean(v[keep])) if n else v)
        design = np.column_stack(columns)
        npar = design.shape[1]
        if n <= npar + 2:
            return result
        w = 1.0 / error[keep]
        a = design[keep] * w[:, None]
        try:
            normal_inv = np.linalg.inv(a.T @ a)
        except np.linalg.LinAlgError:
            return result
        coef = [normal_inv @ (a.T @ (r[keep] * w)) for r in (east, north)]
        model = [design @ c for c in coef]
        chi = np.hypot(east - model[0], north - model[1]) / error
        rchisq = np.sum(chi[keep]**2) / (2 * (n - npar))
        scale = max(rchisq, 1.0)
        fitted = keep
        new = good & (chi < clip * np.sqrt(scale))
        if np.array_equal(new, keep):
            break
        keep = new
    var = normal_inv * scale
    result.update(slope=np.array([coef[0][1], coef[1][1]]),
                  slope_cov=np.diag([var[1, 1], var[1, 1]]),
                  rchisq=rchisq, nstar=n, nclip=int(np.count_nonzero(good) - n),
                  mean_color=float(np.mean(color[fitted])))
    if quadratic:
        result.update(slope2=np.array([coef[0][2], coef[1][2]]),
                      slope2_cov=np.diag([var[2, 2], var[2, 2]]))
    return result
