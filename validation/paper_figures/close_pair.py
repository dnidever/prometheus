"""Draw fitted per-star PSF contours on the manuscript validation residuals."""
from pathlib import Path
import runpy
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
import numpy as np

from prometheus import groupfit, synth

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parents[2]
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})


def contours(ax, psf, stars):
    offsets = np.linspace(-psf.radius, psf.radius, 81)
    for star in stars:
        x, y = star['x'], star['y']
        gx, gy = np.meshgrid(x + offsets, y + offsets)
        model = psf(gx, gy, [1., x, y])
        ax.contour(gx, gy, model, levels=np.max(model) * np.array([.01, .10, .50]),
                   colors='#585858', linewidths=.37, alpha=.80)


def save(fig, name):
    for extension in ['pdf','png']:
        fig.savefig(out / f'{name}.{extension}', dpi=200)
    plt.close(fig)


def crowded():
    tutorial = runpy.run_path(root/'docs/tutorial/crowded_field.py')
    image, psf, truth = synth.tutorial_close_pair()
    merged, merged_labels, split, split_labels = tutorial['detect_pair'](image)
    joint, joint_model, sequential, sequential_model = tutorial['fit_pair'](image,psf,split)
    seed = merged['id','x','y'].copy()
    seed['amp'] = merged['flux'] / psf.flux()
    single, single_model, _ = groupfit.fit(psf,image,seed,fitradius=5,maxiter=40,
                                          minpercdiff=.001,reskyiter=41,skyfit=False)
    fig, axes = plt.subplots(2,3,figsize=(10,6),layout='constrained')
    signal=image.data-image.sky
    upper=[(signal,'Sky-subtracted image','gray',-2,65),
           (np.ma.masked_equal(merged_labels,0),'Deblending off','viridis',0,2),
           (np.ma.masked_equal(split_labels,0),'Deblending on','viridis',0,2)]
    for ax,(pixels,title,cmap,lo,hi) in zip(axes[0],upper):
        ax.imshow(pixels, origin='lower',cmap=cmap,vmin=lo,vmax=hi)
        ax.set_title(title)
    for ax,stars,model,title in zip(axes[1],(single,joint,sequential),
            (single_model,joint_model,sequential_model),
            ('One-source residual',
             f'Simultaneous residual ({max(joint["niter"])} iterations)',
             f'Sequential residual ({max(sequential["niter"])} sweeps)')):
        im=ax.imshow((signal-model.data)/image.error,origin='lower',cmap='RdBu_r',vmin=-5,vmax=5)
        contours(ax,psf,stars)
        ax.set_title(title)
    for ax in axes.flat:
        ax.set(xlim=(15.5,35.5),ylim=(14.5,28.5),xlabel='x (pixels)',ylabel='y (pixels)')
    fig.colorbar(im,ax=axes[1],shrink=.85,ticks=[-5,0,5],label='Residual / pixel uncertainty')
    save(fig,'prometheus-validation-close-pair-contours')


if __name__=='__main__':
    crowded()
