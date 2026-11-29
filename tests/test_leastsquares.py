import numpy as np
import pytest

from prometheus import leastsquares


@pytest.mark.parametrize("weighted", [False, True])
def test_qr_step_matches_explicit_factorization(monkeypatch, weighted):
    rng = np.random.default_rng(72)
    jac = rng.normal(size=(75, 12))
    resid = rng.normal(size=75)
    weight = rng.uniform(0.2, 3.0, size=75) if weighted else None
    original_jac, original_resid = jac.copy(), resid.copy()
    scaled_jac = jac if weight is None else jac * weight[:, None]
    scaled_resid = resid if weight is None else resid * weight
    q, r = np.linalg.qr(scaled_jac)
    expected = np.linalg.inv(r) @ (q.T @ scaled_resid)

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("The full-rank problem should use LAPACK DGELS")

    monkeypatch.setattr(np.linalg, "qr", unexpected_fallback)
    np.testing.assert_allclose(leastsquares.qr_jac_solve(jac, resid, weight), expected,
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(jac, original_jac)
    np.testing.assert_array_equal(resid, original_resid)


def test_qr_step_preserves_zero_column_handling():
    jac = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 2.0],
                    [1.0, 0.0, 3.0], [2.0, 0.0, 4.0]])
    resid = np.array([2.0, 3.0, 5.0, 8.0])
    q, r = np.linalg.qr(jac)
    expected = leastsquares.inverse(r) @ (q.T @ resid)
    np.testing.assert_allclose(leastsquares.qr_jac_solve(jac, resid), expected,
                               rtol=1e-12, atol=1e-12)
