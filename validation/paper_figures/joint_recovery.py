from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from tempfile import TemporaryDirectory
from prometheus import forced
from prometheus._joint_detection import _accumulate, _score

import sys
from validation.forced import make_exposures

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory() as tmp:
    files, _, _, truth, _, _ = make_exposures(Path(tmp), 512, 10, 411, faint_count=40)
    info = forced.getimageinfo(list(map(str,files)),verbose=False)
    merged = forced.makemastertab(info,dcr=.35)
    detected = forced.joint_master(files,use_catalog_seeds=False,refine=True,verbose=False)
    centroid = truth[185:][20]
    grid = WCS(naxis=2)
    grid.wcs.ctype = ['RA---TAN','DEC--TAN']
    grid.wcs.crval = [centroid.ra.deg,centroid.dec.deg]
    grid.wcs.crpix = [1.,1.]
    step = .25
    grid.wcs.cdelt = [step/3600]*2
    px,py = grid.world_to_pixel(truth[185:])
    start = np.floor([px.min()-13,py.min()-13]).astype(int)
    end = np.ceil([px.max()+13,py.max()+13]).astype(int)
    nx,ny = end-start
    planes = [np.zeros((ny,nx)),np.zeros((ny,nx)),np.zeros((ny,nx),dtype='uint32')]
    for index,image in enumerate(info):
        _accumulate(dict(image,joint_flux_scale=1.),(start,end),grid,start,planes,None,.35)
        if index == 0:
            single = _score(*planes,1)
    joint = _score(*planes,2)
    fig, axes = plt.subplots(2,1,figsize=(8.6,4.5),sharex=True)
    fig.subplots_adjust(left=.105,right=.88,bottom=.13,top=.93,hspace=.40)
    extent = (np.array([start[0],end[0],start[1],end[1]])-.5)*step
    for ax,values,cat,label,method in zip(axes,[single,joint],[merged,detected],
                                  ['One-visit significance map','Ten-visit joint significance map'],
                                  ['Ten-visit catalog merge','Joint detection']):
        sky = SkyCoord(cat['ra'],cat['dec'],unit='deg')
        _,sep,_ = truth[185:].match_to_catalog_sky(sky)
        recovered = sep.arcsec < .25
        im = ax.imshow(np.ma.masked_invalid(values),origin='lower',extent=extent,
                       cmap='gray_r',vmin=-3,vmax=8,aspect='equal')
        ax.scatter(px[~recovered]*step,py[~recovered]*step,s=23,facecolors='none',
                   edgecolors='#ac4b0f',marker='s',linewidths=.85,label='Missed injection')
        ax.scatter(px[recovered]*step,py[recovered]*step,s=29,facecolors='none',
                   edgecolors='#007985',linewidths=.95,label='Recovered injection')
        ax.set(xlim=extent[:2],ylim=extent[2:],ylabel='North (arcsec)')
        ax.set_title(label, fontsize=10, pad=5)
        ax.text(0.99, 0.96, f'{method}: {recovered.sum()}/40 recovered',
                transform=ax.transAxes, va='top', ha='right', fontsize=8,
                bbox=dict(facecolor='white', edgecolor='none', alpha=.92))
    axes[-1].set_xlabel('East offset (arcsec)')
    cb = fig.add_axes([.90,.26,.018,.54])
    fig.colorbar(im,cax=cb,label='Matched-filter significance (σ)',ticks=[-3,0,3,5,8])
    fig.text(.49,.025,'Orange squares: missed injections     •     Teal circles: recovered injections',ha='center',fontsize=9)
    for ext in ('pdf','png'):
        fig.savefig(out/f'prometheus-joint-recovery-images.{ext}',dpi=210)
