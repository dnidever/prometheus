"""Compare detection and PSF fits for a synthetic close pair."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from prometheus import allfit, detection, groupfit, models
from prometheus.ccddata import CCDData


def simulate():
    # [simulate]
    psf = models.PSFGaussian([1.35, 1.35, 0.0], npix=17)
    truth = [(70.0, 23.2, 21.1), (56.0, 28.5, 21.4)]  # amplitude, x, y
    y, x = np.mgrid[:44, :55]
    sky = np.full(x.shape, 20.0)
    error = np.ones_like(sky)
    rng = np.random.default_rng(11)
    data = sky + rng.normal(0, 1, x.shape)
    for star in truth:
        data += psf(x, y, star)
    image = CCDData(data, sky=sky, error=error)
    # [/simulate]
    return image, psf, truth


def detect_pair(image):
    # [detect]
    options = dict(nsigma=3, fwhm=None, segmentation_map=True)
    merged, merged_labels = detection.detect(image, **options)
    split, split_labels = detection.detect(image, native_deblend=True, **options)
    # [/detect]
    if len(merged) != 1 or len(split) != 2:
        raise RuntimeError(f"Expected one merged and two split detections, got {len(merged)} and {len(split)}")
    return merged, merged_labels, split, split_labels


def fit_pair(image, psf, split):
    # [fit]
    seeds = split["id", "x", "y"].copy()
    seeds["amp"] = split["flux"] / psf.flux()
    seeds["group_id"] = 1
    options = dict(fitradius=5, maxiter=40, minpercdiff=0.001,
                   reskyiter=41, skyfit=False)
    simultaneous, simultaneous_model, _ = groupfit.fit(
        psf, image, seeds.copy(), **options
    )
    sequential, sequential_model, _ = allfit.fit(
        psf, image, seeds.copy(), method="sequential", **options
    )
    # [/fit]
    return simultaneous, simultaneous_model, sequential, sequential_model


def plot(image, merged_labels, split_labels, models_with_titles, output):
    sky_subtracted = image.data - image.sky
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), layout="constrained")
    panels = [
        (sky_subtracted, "Sky-subtracted image", "gray", -2, 65),
        (np.ma.masked_equal(merged_labels, 0), "Deblending off", "viridis", 0, 2),
        (np.ma.masked_equal(split_labels, 0), "Deblending on", "viridis", 0, 2),
    ]
    panels.extend(
        (sky_subtracted - model.data, title, "RdBu_r", -5, 5)
        for model, title in models_with_titles
    )
    for ax, (data, title, cmap, vmin, vmax) in zip(axes.flat, panels):
        artist = ax.imshow(data, origin="lower", interpolation="nearest",
                           cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set(title=title, xlim=(15.5, 35.5), ylim=(14.5, 28.5),
               xlabel="x (pixels)", ylabel="y (pixels)")
    fig.colorbar(artist, ax=axes[1], label="Residual (counts / pixel)", shrink=0.85)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=Path)
    output = parser.parse_args().figure
    image, psf, truth = simulate()
    merged, merged_labels, split, split_labels = detect_pair(image)
    simultaneous, simultaneous_model, sequential, sequential_model = fit_pair(image, psf, split)

    one = merged["id", "x", "y"].copy()
    one["amp"] = merged["flux"] / psf.flux()
    _, one_model, _ = groupfit.fit(
        psf, image, one, fitradius=5, maxiter=40, minpercdiff=0.001,
        reskyiter=41, skyfit=False,
    )
    for name, result in (("Simultaneous", simultaneous), ("Sequential", sequential)):
        print(name)
        print(result["x", "y", "flux", "flux_error"])
    print("Injected fluxes:", [round(star[0] * psf.flux(), 2) for star in truth])
    plot(image, merged_labels, split_labels, [
        (one_model, "One-source residual"),
        (simultaneous_model, "Simultaneous residual"),
        (sequential_model, "Sequential residual"),
    ], output)


if __name__ == "__main__":
    main()
