"""Generate the fixed-seed, matched-input NIRCam mock for ALLSTAR."""
import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.special import erf


def main(run):
    run.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(2609278)
    with np.load(Path(__file__).with_name('allstar_nircam_inputs.npz')) as fixture:
        t = fixture['sources']
        mask = fixture['mask']
        header = fits.Header.fromstring(fixture['header'].item(), sep='\n')
    ny, nx = mask.shape
    ids = np.arange(1, len(t) + 1)
    flux = np.asarray(t['flux']) * 200.
    xy = np.column_stack((t['x'], t['y']))
    seed_xy = xy + rng.normal(0., .15, xy.shape)
    seed_flux = flux * np.exp(rng.normal(0., .1, len(t)))
    sky, gain, read_e, sigma = 100., 2., 6., .80
    radius, fit_radius = 8, 4.
    zeropoint = 25.
    model = np.zeros(mask.shape)
    ix, iy = np.rint(xy).astype(int).T
    for dy in range(-radius, radius + 1):
        y = iy + dy
        delta_y = y - xy[:, 1]
        wy = .5 * (erf((delta_y + .5) / (2**.5 * sigma)) -
                   erf((delta_y - .5) / (2**.5 * sigma)))
        for dx in range(-radius, radius + 1):
            x = ix + dx
            delta_x = x - xy[:, 0]
            wx = .5 * (erf((delta_x + .5) / (2**.5 * sigma)) -
                       erf((delta_x - .5) / (2**.5 * sigma)))
            take = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
            np.add.at(model, (y[take], x[take]), (flux * wx * wy)[take])
    read_adu = read_e / gain
    error = np.sqrt((model + sky) / gain + read_adu**2)
    data = (rng.poisson((model + sky) * gain) / gain +
            rng.normal(0., read_adu, model.shape)).astype(np.float32)
    data[mask] = -1.e6
    header['BUNIT'], header['GAIN'], header['RDNOISE'], header['SKYADU'] = 'adu', gain, read_e, sky
    fits.writeto(run / 'mock.fits', data, header)
    fits.writeto(run / 'mock.err.fits', error.astype(np.float32), header)
    fits.writeto(run / 'mock.mask.fits', mask.astype(np.uint8), header)
    truth = Table(dict(id=ids, x=xy[:,0], y=xy[:,1], flux=flux,
                       seed_x=seed_xy[:,0], seed_y=seed_xy[:,1], seed_flux=seed_flux))
    truth.write(run / 'truth.fits')

    with (run / 'mock.ap').open('w') as f:
        f.write(' NL    NX    NY  LOWBAD HIGHBAD  THRESH     AP1  PH/ADU  RNOISE    FRAD\n')
        f.write(f' {1:2d}{nx:6d}{ny:6d}' +
                ''.join(f'{value:8.1f}' for value in (0,999000,4,6,gain,read_adu,fit_radius)) + '\n\n')
        for id_, (x, y), ff in zip(ids, seed_xy + 1., seed_flux):
            m = zeropoint - 2.5*np.log10(ff)
            f.write(f'{id_:7d} {x:10.5f} {y:10.5f} {m:10.6f} {.02:10.4f} {sky:10.3f}\n')



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
