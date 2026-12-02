"""Validate science-image coaddition on independent, dithered mock visits."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from prometheus import CCDData, coadd
from prometheus.detection import detect
from prometheus.models import PSFGaussian


def make_grid(size, shift=(0., 0.), rotation=0.):
    grid = WCS(naxis=2)
    grid.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    grid.wcs.crval = [359.999, 32.]
    grid.wcs.crpix = (size + 1) / 2 + np.asarray(shift)
    grid.wcs.cdelt = [-.25 / 3600, .25 / 3600]
    c, s = np.cos(rotation), np.sin(rotation)
    grid.wcs.pc = [[c, -s], [s, c]]
    grid.array_shape = (size, size)
    return grid


def make_exposures(seed, size, count):
    rng = np.random.default_rng(seed)
    grid = make_grid(size)
    axis = np.linspace(.16 * size, .84 * size, 11)
    gx, gy = np.meshgrid(axis, axis)
    truth = np.column_stack((gx.ravel(), gy.ravel()))
    truth += rng.uniform(-2., 2., truth.shape)
    amplitude = np.geomspace(4., 80., len(truth))
    rng.shuffle(amplitude)
    skypos = grid.pixel_to_world(*truth.T)
    y, x = np.indices((size, size))
    images = []
    for visit in range(count):
        wcs = make_grid(size, rng.uniform(-4., 4., 2), rng.uniform(-.12, .12))
        px, py = wcs.world_to_pixel(skypos)
        sigma = 4.5 + visit / max(1, count - 1) * 2.
        background = 90. + .025 * x - .013 * y
        error = sigma * (1. + .15 * x / size)
        data = background + rng.normal(size=x.shape) * error
        psf = PSFGaussian([1.25, 1.25, 0.], npix=13)
        psf.add(data, np.rec.fromarrays([px, py, amplitude, np.zeros(len(truth))],
                                      names=['x', 'y', 'amp', 'sky']), nocopy=True)
        mask = rng.random(x.shape) < .004
        mask[:3, :] = True
        images.append(CCDData(data, error=error, mask=mask, sky=background, wcs=wcs,
                              meta=wcs.to_header()))
    return grid, truth, amplitude, images


def recovery(image, truth):
    cat = detect(image, nsigma=3.5, native_deblend=True, filtered_noise=True)
    pos = np.column_stack((cat['x'], cat['y']))
    edges = cKDTree(pos).sparse_distance_matrix(cKDTree(truth), 1.5, output_type='ndarray')
    taken = np.zeros(len(cat), dtype=bool)
    matched = np.zeros(len(truth), dtype=bool)
    distances = []
    for detected, injected, distance in np.sort(edges, order='v'):
        if not taken[detected] and not matched[injected]:
            taken[detected] = matched[injected] = True
            distances.append(distance)
    return dict(detections=len(cat), matched=int(matched.sum()), unmatched=int((~taken).sum()),
                centroid_rms_pixels=float(np.sqrt(np.mean(np.square(distances)))),
                recovery=matched)


def make_figure(path, single, stacks, amplitude, matched):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1))
    fig.subplots_adjust(left=.035, right=.985, top=.86, bottom=.22, wspace=.36)
    for ax, image, title in zip(axes[:2], [single, stacks['lanczos']],
                                ['One visit', 'Lanczos-3 stack']):
        data = image.data
        n = data.shape[0]
        region = np.s_[n//3:2*n//3, n//3:2*n//3]
        ax.imshow(data[region], origin='lower', cmap='gray_r', vmin=-6., vmax=25.,
                  interpolation='nearest')
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    bins = [4., 7., 12., 21., 36., 61., 81.]
    centers = np.sqrt(np.asarray(bins[:-1]) * bins[1:])
    for name, label in [('single', 'One visit'), ('bilinear', 'Bilinear stack'),
                        ('lanczos', 'Lanczos-3 stack')]:
        fraction = [matched[name][(amplitude >= a) & (amplitude < b)].mean()
                    for a, b in zip(bins, bins[1:])]
        axes[2].plot(centers, fraction, marker='o', ms=3, lw=1.3, label=label)
    axes[2].set(xscale='log', ylim=(-.04, 1.07), xlabel='Injected peak (counts)',
                ylabel='Recovery fraction')
    from matplotlib.ticker import NullFormatter, NullLocator
    ticks = [5, 10, 20, 40, 80]
    axes[2].set_xticks(ticks, labels=[str(tick) for tick in ticks])
    axes[2].xaxis.set_minor_locator(NullLocator())
    axes[2].xaxis.set_minor_formatter(NullFormatter())
    axes[2].legend(loc='lower right', fontsize=7, frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=812)
    parser.add_argument('--size', type=int, default=192)
    parser.add_argument('--visits', type=int, default=6)
    parser.add_argument('--output', type=Path, default=Path('coadd-report.json'))
    parser.add_argument('--figure', type=Path)
    parser.add_argument('--save-exposures', type=Path)
    args = parser.parse_args()
    if args.size < 128 or args.visits < 2:
        parser.error('Use at least 128 pixels per side and two visits')
    grid, truth, amplitude, images = make_exposures(args.seed, args.size, args.visits)
    if args.save_exposures:
        args.save_exposures.mkdir(parents=True, exist_ok=True)
        for visit, image in enumerate(images):
            header = image.wcs.to_header()
            header['BUNIT'] = 'adu'
            with fits.HDUList([
                fits.PrimaryHDU(),
                fits.ImageHDU(image.data, header, name='SCI'),
                fits.ImageHDU(image.error, name='ERR'),
                fits.ImageHDU(image.mask.astype(np.uint8), name='MASK'),
                fits.ImageHDU(image.sky, name='SKY'),
            ]) as hdus:
                hdus.writeto(args.save_exposures / f'visit-{visit:02}.fits', overwrite=True)
        np.savetxt(args.save_exposures / 'injections.csv', np.column_stack((truth, amplitude)),
                   delimiter=',', header='output_x,output_y,peak_counts', comments='')
    stacks = {}
    results = {}
    matched = {}
    for kernel in ('bilinear', 'lanczos'):
        options = dict(output_wcs=grid, resampling=kernel, subtract_sky=True,
                       return_coverage=True)
        start = perf_counter()
        stack, count = coadd(images, **options)
        seconds = perf_counter() - start
        reference, reference_count = coadd(images, projection='exact', **options)
        stacks[kernel] = stack
        result = recovery(stack, truth)
        matched[kernel] = result.pop('recovery')
        overlap = ~stack.mask & ~reference.mask
        result.update(seconds=seconds,
                      coverage_disagreements=int(np.sum(count != reference_count)),
                      projection_rms_counts=float(np.sqrt(np.mean(
                          np.square(stack.data[overlap] - reference.data[overlap])))))
        results[kernel] = result
    single_truth = np.column_stack(images[0].wcs.world_to_pixel(grid.pixel_to_world(*truth.T)))
    results['single'] = recovery(images[0], single_truth)
    matched['single'] = results['single'].pop('recovery')
    report = dict(seed=args.seed, visits=args.visits, size=args.size, injected=len(truth),
                  match_radius_pixels=1.5, results=results)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if args.figure:
        single_on_grid = coadd(images[:1], output_wcs=grid, subtract_sky=True,
                               resampling='lanczos')
        make_figure(args.figure, single_on_grid, stacks, amplitude, matched)
    if (any(results[k]['matched'] < results['single']['matched'] or
            results[k]['projection_rms_counts'] > .02 for k in stacks) or
            results['lanczos']['matched'] < .8 * len(truth)):
        raise SystemExit('Coadd validation failed')


if __name__ == '__main__':
    main()
