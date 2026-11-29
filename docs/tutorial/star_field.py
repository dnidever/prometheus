"""Generate the synthetic FITS image and figures used in the tutorial."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.patches import Ellipse

from prometheus import aperture, detection, morphology
from prometheus.ccddata import CCDData
from prometheus.prometheus import run


def make_field(path):
    # [image]
    rng = np.random.default_rng(23)
    y, x = np.mgrid[:240, :240]
    data = 40 + 0.035 * x + 0.02 * y + rng.normal(0, 1, x.shape)
    for row in range(16, 225, 16):
        for col in range(16, 225, 16):
            xc, yc = (col, row) + rng.uniform(-2, 2, size=2)
            peak = np.exp(rng.uniform(np.log(35), np.log(1200)))
            data += peak * np.exp(-((x - xc)**2 + (y - yc)**2) / (2 * 1.3**2))

    mask = (x >= 104) & (x < 108) & (y >= 72) & (y < 88)
    header = fits.Header({"IMAGTYPE": "Prometheus", "BUNIT": "adu", "GAIN": 1})
    fits.HDUList([
        fits.PrimaryHDU(data, header=header),
        fits.ImageHDU(np.ones_like(data), name="ERROR"),
        fits.ImageHDU(mask.astype(np.uint8), name="MASK"),
    ]).writeto(path, overwrite=True)
    # [/image]


def extract(path):
    # [extraction]
    image = CCDData.read(str(path))
    sky = image.sky
    objects, segments = detection.detect(
        image, nsigma=3, native_deblend=True, segmentation_map=True
    )
    # [/extraction]
    return image, sky, objects, segments


def measure(image, objects, segments):
    # [measurements]
    shapes = morphology.measure(image, objects, radius=6, segmentation=segments)
    phot = aperture.aperphot(image, objects, aper=(3, 5), robust=True)
    print(shapes["id", "morph_a", "morph_b", "morph_rhalf"][:5])
    print(phot["id", "flux_aper2", "flux_robust_aper2", "flag_robust_aper2"][:5])
    # [/measurements]
    return shapes, phot


def fit(path):
    # [fit]
    catalog, model, sky, psf = run(
        str(path), ndetsigma=3, npsfpix=15, psfrobust=True, native_deblend=True
    )
    print(catalog["x", "y", "psfflux", "psfflux_error"][:5])
    # [/fit]
    return catalog, model, sky, psf


def show_field(ax, data, title, **kwargs):
    artist = ax.imshow(data, origin="lower", interpolation="nearest", **kwargs)
    ax.set(title=title, xlabel="x (pixels)", ylabel="y (pixels)")
    return artist


def save_extraction(image, sky, objects, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    background = show_field(axes[0], sky, "Estimated sky", cmap="viridis")
    fig.colorbar(background, ax=axes[0], label="Counts / pixel", shrink=0.8)
    show_field(axes[1], image.data - sky, "Sky-subtracted image and detections",
               cmap="gray", vmin=-2, vmax=45)
    axes[1].scatter(objects["x"], objects["y"], s=17, facecolors="none",
                    edgecolors="#66e0ff", linewidths=0.65)
    fig.savefig(out / "extraction.png", dpi=150)
    plt.close(fig)


def save_measurements(image, sky, shapes, phot, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    show_field(axes[0], image.data - sky, "Second-moment ellipses",
               cmap="gray", vmin=-2, vmax=50)
    for row in shapes:
        if 64 < row["morph_x"] < 124 and 64 < row["morph_y"] < 124:
            axes[0].add_patch(Ellipse(
                (row["morph_x"], row["morph_y"]), 4 * row["morph_a"],
                4 * row["morph_b"], angle=np.degrees(row["morph_theta"]),
                facecolor="none", edgecolor="#66e0ff", linewidth=1,
            ))
    axes[0].set(xlim=(64, 124), ylim=(64, 124))
    ordinary = np.asarray(phot["flux_aper2"])
    robust = np.asarray(phot["flux_robust_aper2"])
    valid = np.isfinite(robust) & (ordinary > 0) & (robust > 0)
    flags = np.asarray(phot["flag_robust_aper2"])
    ax = axes[1]
    for selection, label, color in (
        (valid & (flags == 0), "No robust flags", "#0072b2"),
        (valid & (flags != 0), "Robust flags set", "#d55e00"),
    ):
        ax.scatter(ordinary[selection], robust[selection], s=14, alpha=0.7,
                   color=color, label=label)
    limits = (min(ordinary[valid].min(), robust[valid].min()),
              max(ordinary[valid].max(), robust[valid].max()))
    ax.plot(limits, limits, color="0.4", linewidth=1, linestyle="--")
    ax.set(xscale="log", yscale="log", title="5-pixel aperture",
           xlabel="Ordinary flux (counts)", ylabel="Robust flux (counts)")
    ax.legend(loc="upper left", fontsize="small")
    fig.savefig(out / "measurements.png", dpi=150)
    plt.close(fig)


def save_fit(image, model, psf, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    show_field(axes[0], psf(), "Fitted PSF", cmap="magma")
    show_field(axes[1], model.data, "Stellar model", cmap="gray", vmin=-2, vmax=45)
    residual = np.ma.array(image.data - image.sky - model.data, mask=image.mask)
    artist = show_field(axes[2], residual, "Fit residual", cmap="RdBu_r", vmin=-4, vmax=4)
    fig.colorbar(artist, ax=axes[2], label="Counts / pixel", shrink=0.8)
    fig.savefig(out / "psf-fit.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    path = out / "star-field.fits"
    make_field(path)
    image, sky, objects, segments = extract(path)
    shapes, phot = measure(image, objects, segments)
    catalog, model, _, psf = fit(path)
    save_extraction(image, sky, objects, out)
    save_measurements(image, sky, shapes, phot, out)
    save_fit(image, model, psf, out)
    print(f"{len(objects)} detections, {len(catalog)} fitted sources")
    print(f"Fitted PSF FWHM = {psf.fwhm():.2f} pixels")


if __name__ == "__main__":
    main()
