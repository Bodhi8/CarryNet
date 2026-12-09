"""Property tests for CARRY-Net's guarantees.

The paper claims two properties hold by construction: every decoded curve respects
the cash-and-carry bound (Proposition 2), and the Working layer is decreasing and
convex in inventory (Proposition 1). These tests check both on random inputs, plus
the autodiff engine and the synthetic market's ground truth.
"""

import numpy as np
import pytest

import carry2
import datagen
from nanograd import Param, T

TOL = 1e-12


def _max_carry_excess(log_curves):
    """Largest amount by which any adjacent tenor pair exceeds the full-carry cap."""
    log_curves = np.atleast_2d(log_curves)
    gaps = np.diff(log_curves, axis=1)
    caps = (carry2.CBAR + 0.002) * np.diff(carry2.TAU)
    return float((gaps - caps).max())


@pytest.mark.parametrize("seed", range(5))
def test_projection_enforces_full_carry_bound(seed):
    rng = np.random.default_rng(seed)
    raw = np.cumsum(rng.normal(0.0, 0.05, size=(200, carry2.M)), axis=1)
    assert _max_carry_excess(raw) > 0  # the raw curves do break the bound
    projected = carry2.project_full_carry_np(raw)
    assert _max_carry_excess(projected) <= TOL


def test_projection_leaves_admissible_curves_unchanged():
    flat = np.tile(np.linspace(4.0, 4.01, carry2.M), (10, 1))
    assert _max_carry_excess(flat) <= 0
    np.testing.assert_allclose(carry2.project_full_carry_np(flat), flat)


@pytest.mark.parametrize("seed", range(5))
def test_decoded_curves_respect_full_carry_bound(seed):
    rng = np.random.default_rng(seed)
    n_feat = datagen.fourier_feats(np.array([100.0])).shape[1]
    for _ in range(100):
        s = rng.normal(4.0, 0.5)
        d = rng.normal(0.0, 0.3)  # includes negative convenience yields, the hard case
        kappa = rng.uniform(0.2, 5.0)
        gamma = rng.normal(0.0, 0.05, size=n_feat)
        dphi = rng.normal(0.0, 1.0, size=(carry2.M, n_feat))
        curve = carry2.decode_curve_np(s, d, kappa, gamma, dphi)
        assert _max_carry_excess(curve) <= TOL


@pytest.mark.parametrize("seed", range(10))
def test_working_layer_is_decreasing_and_convex(seed):
    layer = carry2.WorkingLayer(np.random.default_rng(seed))
    inventory = np.linspace(-3.0, 3.0, 301)
    delta = layer.np_eval(inventory)
    assert np.all(np.diff(delta) <= 1e-12)
    assert np.all(np.diff(delta, n=2) >= -1e-12)


def test_true_working_curve_is_decreasing_and_convex():
    inventory = np.linspace(-2.0, 3.0, 201)
    delta = datagen.working_true(inventory)
    assert np.all(np.diff(delta) < 0)
    assert np.all(np.diff(delta, n=2) > 0)


def test_simulation_is_reproducible():
    a = datagen.simulate(T=300, seed=11)
    b = datagen.simulate(T=300, seed=11)
    c = datagen.simulate(T=300, seed=12)
    for key in ("y", "logF_clean", "I", "delta"):
        np.testing.assert_array_equal(a[key], b[key])
    assert not np.array_equal(a["y"], c["y"])


def test_autodiff_matches_finite_differences():
    rng = np.random.default_rng(0)
    W1 = Param(rng.normal(0, 0.5, (4, 5)))
    W2 = Param(rng.normal(0, 0.5, (5, 3)))
    b = Param(rng.normal(0, 0.5, (1, 5)))
    x = T(rng.normal(0, 1, (7, 4)))

    def loss():
        h = (x.mm(W1) + b).tanh()
        o = h.mm(W2).softplus()
        return (o * o).mean() + (o.exp().col(0)).sum() * 1e-3 + T.cat([h, o]).sq().mean()

    L = loss()
    L.backward()
    eps = 1e-6
    for P in (W1, W2, b):
        num = np.zeros_like(P.v)
        for idx in np.ndindex(P.v.shape):
            old = P.v[idx]
            P.v[idx] = old + eps
            lp = loss().v.item()
            P.v[idx] = old - eps
            lm = loss().v.item()
            P.v[idx] = old
            num[idx] = (lp - lm) / (2 * eps)
        err = np.abs(num - P.g).max() / (np.abs(num).max() + 1e-9)
        assert err < 1e-5
