"""Validate joint matched-filter detection with independently generated visits."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from prometheus import _joint_detection as joint
from prometheus import forced, models


def simulate(size, visits, seed):
    rng = np.random.default_rng(seed)
    axis = np.linspace(.12 * size, .88 * size, 15)
    x, y = np.meshgrid(axis, axis)
    truth = np.column_stack((x.ravel(), y.ravel())) + rng.uniform(-2., 2., (x.size, 2))
    flux = np.geomspace(12., 950., len(truth))
    rng.shuffle(flux)
    grid = WCS(naxis=2)
    grid.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    grid.wcs.crval = [359.999, 32.]
    grid.wcs.crpix = [(size + 1) / 2] * 2
    grid.wcs.cdelt = [-.25 / 3600, .25 / 3600]
    positions = grid.pixel_to_world(*truth.T)
    yy, xx = np.indices((size, size))
    images = []
    for k in range(visits):
        wcs = grid.deepcopy()
        wcs.wcs.crpix += rng.uniform(-3., 3., 2)
        theta = rng.uniform(-.13, .13)
        c, s = np.cos(theta), np.sin(theta)
        wcs.wcs.pc = [[c, -s], [s, c]]
        px, py = wcs.world_to_pixel(positions)
        psf = models.PSFGaussian([1.02 + .03 * k, 1.15, theta], npix=13)
        stars = np.rec.fromarrays((px, py, flux / psf.flux(), np.zeros(len(truth))),
                                  names='x,y,amp,sky')
        stellar = psf.add(np.zeros(xx.shape), stars, nocopy=True)
        error = 4.5 + .13 * k + xx / size
        noise = rng.normal(size=xx.shape) * error
        good = rng.random(xx.shape) > .004
        good[0:3, :] = False
        images.append(dict(nx=size, ny=size, wcs=wcs, psf=psf, cenra=359.999, cendec=32.,
                           filter='mock', weight=np.where(good, error**-2, 0.),
                           noise=np.where(good, noise, 0.),
                           stars=np.where(good, stellar, 0.)))
    return images, grid, truth, flux


def search(images, scenario, threshold):
    original = joint._find_peaks
    saved = {}

    def find(planes, limit, min_visits):
        saved['score'] = joint._score(*planes, min_visits)
        saved['full'] = planes[2] == len(images)
        return original(planes, limit, min_visits)

    def visit(info, seeds, match_radius):
        if scenario == 'noise_only':
            signal = info['noise']
        elif scenario == 'stars_only':
            signal = info['stars']
        else:
            signal = info['stars'] + info['noise']
        return signal, info['weight']

    with patch.object(joint, '_visit_image', visit), patch.object(joint, '_find_peaks', find):
        result = joint.build_master(images, forced.makemastertab, use_catalog_seeds=False,
                                    threshold=threshold)
    return result, saved['score'], saved['full']


def match(catalog, grid, truth):
    sky = SkyCoord(catalog['ra'], catalog['dec'], unit='deg')
    positions = np.column_stack(grid.world_to_pixel(sky))
    matched = np.zeros(len(positions), dtype=bool)
    seen = np.zeros(len(truth), dtype=bool)
    pairs = cKDTree(positions).sparse_distance_matrix(cKDTree(truth), 1.0, output_type='ndarray')
    for row, star, _ in np.sort(pairs, order='v'):
        if not matched[row] and not seen[star]:
            matched[row] = seen[star] = True
    return matched


def plot(path, signal, noise, full, scores, matched, threshold):
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    fig, (image, hist, tail) = plt.subplots(1, 3, figsize=(9.6, 3.2))
    fig.subplots_adjust(left=.07, right=.985, top=.89, bottom=.20, wspace=.45)
    cy, cx = np.array(signal.shape) // 2
    patch = signal[cy - 60:cy + 60, cx - 60:cx + 60]
    image.imshow(patch, origin='lower', cmap='gray_r', vmin=-3., vmax=16.)
    image.set(title='Joint map cutout', xticks=[], yticks=[])
    bins = np.linspace(-6., 12., 145)
    for mask, values, color, label in [
        (full, signal, '#00848b', 'Stars + noise'), (full, noise, '#ce561c', 'Noise only'),
    ]:
        sample = values[mask]
        count, _ = np.histogram(sample, bins)
        hist.stairs(count / (len(sample) * np.diff(bins)), bins, label=label, color=color)
    x = np.linspace(-6, 8, 200)
    hist.plot(x, norm.pdf(x), '--', color='.35', lw=1, label='Unit Gaussian')
    hist.set(xlabel='Joint score', ylabel='Pixel density', title='Score distribution',
             yscale='log', ylim=(1.e-5, 1.))
    hist.legend(frameon=False, fontsize=7)
    cutoffs = np.geomspace(threshold, np.max(scores, initial=threshold), 200)
    for keep, color, label in [
        (matched, '#00848b', 'Matched'), (~matched, '#ce561c', 'Unmatched'),
    ]:
        group = np.sort(scores[keep])
        counts = len(group) - np.searchsorted(group, cutoffs)
        valid = counts > 0
        tail.plot(cutoffs[valid], counts[valid], color=color, label=label)
    tail.set(xscale='log', xlabel='Minimum joint score', ylabel='Peaks retained',
             title='Catalog peaks', yscale='log')
    tail.legend(frameon=False, fontsize=7)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=411)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--visits', type=int, default=10)
    parser.add_argument('--threshold', type=float, default=5.)
    parser.add_argument('--output', type=Path, default=Path('joint-report.json'))
    parser.add_argument('--figure', type=Path)
    args = parser.parse_args()
    if args.size < 128 or args.visits < 2:
        parser.error('Use at least 128 pixels per side and two exposures')
    images, grid, truth, _ = simulate(args.size, args.visits, args.seed)
    sources, signal, _ = search(images, 'stars_and_noise', args.threshold)
    null, noise, full = search(images, 'noise_only', args.threshold)
    noiseless, _, _ = search(images, 'stars_only', args.threshold)
    matched = match(sources, grid, truth)
    noiseless_matched = match(noiseless, grid, truth)
    scores = np.asarray(sources['joint_snr'])
    sigma = float(np.std(noise[full]))
    report = dict(seed=args.seed, visits=args.visits, size=args.size, injected=len(truth),
                  threshold=args.threshold, null_mean=float(np.mean(noise[full])),
                  null_sigma=sigma, noise_only_peaks=len(null), matched=int(matched.sum()),
                  unmatched=int((~matched).sum()), noiseless_unmatched=int((~noiseless_matched).sum()),
                  match_radius_detector_pixels=1.,
                  thresholds={str(t): dict(matched=int(np.sum(matched & (scores >= t))),
                                           unmatched=int(np.sum(~matched & (scores >= t))))
                              for t in (args.threshold, 10., 15.) if t >= args.threshold})
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if args.figure:
        plot(args.figure, signal, noise, full, scores, matched, args.threshold)
    if not (0.7 <= sigma <= 1.1 and matched.sum() >= .65 * len(truth)):
        raise SystemExit('Joint detection validation failed')


if __name__ == '__main__':
    main()
