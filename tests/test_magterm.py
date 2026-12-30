"""Tests for the magnitude-dependent astrometric term in forced()."""
import numpy as np
import pytest

from prometheus import forced
from test_dcr import _image_survey


def test_magnitude_shifts_formula():
    """magnitude_shifts gives offsets[j] + slopes[j] * (mag - m0), NaN-safe."""
    mag = np.array([18.0, 20.0, np.nan])
    slopes = np.array([[1.0, 2.0], [-1.0, 0.5]])
    offsets = np.array([[3.0, 0.0], [0.0, -4.0]])
    objindex = np.array([0, 1, 2, 0])
    imindex = np.array([0, 1, 1, 1])
    shift = forced.magnitude_shifts(dict(mag=mag, m0=19.0, slopes=slopes, offsets=offsets),
                                    objindex, imindex, 2)
    expect = np.array([[3.0 - 1.0, -2.0],      # mag 18, exposure 0
                       [-1.0, -4.0 + 0.5],     # mag 20, exposure 1
                       [0.0, -4.0],            # unknown magnitude: offset only
                       [1.0, -4.0 - 0.5]])     # mag 18, exposure 1
    assert np.allclose(shift, expect)
    with pytest.raises(ValueError):
        forced.magnitude_shifts(dict(mag=mag, slopes=slopes), objindex, imindex, 2)
    with pytest.raises(ValueError):
        forced.magnitude_shifts(dict(mag=mag, m0=19.0, slopes=slopes[:1]), objindex, imindex, 2)


def test_forced_magterm_removes_magnitude_dependent_motion(tmp_path):
    """A magnitude term that drifts with time biases the fitted motions by
    magnitude; passing the same term as magterm= removes that bias."""
    rng = np.random.default_rng(31)
    nexp, rate = 14, 4.0          # slope drifts by 4 mas/mag per year (north)
    state = {}

    def extra(j, years, amps):
        """Inject slope(t) * (mag - m0) in north, recording the per-exposure slope."""
        mag = -2.5 * np.log10(amps)
        state['mag'] = mag
        state.setdefault('slopes', np.zeros((nexp, 2)))[j] = (0.0, rate * years)
        return np.column_stack((np.zeros(len(amps)), rate * years * (mag - mag.mean())))

    files, master, epoch, _ = _image_survey(tmp_path, rng, nstar=36, nexp=nexp, k=0.0,
                                            translation_sigma=0.0, pm=(0.0, 0.0), extra=extra)
    mag, m0 = state['mag'], state['mag'].mean()
    opts = dict(mastertab=master, refepoch=epoch, verbose=False, maxiter=15)
    plain, _ = forced.forced(files, **opts)
    fixed, meas = forced.forced(files, magterm=dict(mag=mag, m0=m0, slopes=state['slopes']), **opts)
    assert {'mag_east', 'mag_north'}.issubset(meas.colnames)
    assert fixed.meta['magterm_m0'] == pytest.approx(m0)

    def mag_slope(t):
        """Slope of the fitted pmDec against magnitude, mas/yr per mag."""
        return np.polyfit(mag, np.asarray(t['cenpmdec'], float), 1)[0]

    # The plain fit follows the injected drift; the corrected fit does not.
    assert mag_slope(plain) == pytest.approx(rate, abs=0.5)
    assert abs(mag_slope(fixed)) < 0.1 * rate
