"""Tests for amls_bounded_estimate_phi_mass (callable-phi bounded AMLS).

Two contracts:

1. Delegation equivalence: `amls_bounded_estimate_union_mass` must
   produce bit-identical results to calling
   `amls_bounded_estimate_phi_mass` with the equivalent union closure
   (same RNG stream — the refactor moved the body, not the math).
2. Order-statistic phi: a top-k margin implemented with `kthvalue`
   drives the chain correctly (detects mass iff k competitors can
   simultaneously reach the reference coordinate).
"""
import numpy as np
import pytest
import torch

from n2v.probabilistic.flow.amls_bounded import (
    _phi_union_torch,
    amls_bounded_estimate_phi_mass,
    amls_bounded_estimate_union_mass,
)
from n2v.sets.halfspace import HalfSpace


class _IdentityFlow:
    """Trivial 'flow' whose inverse is the identity (same stub as
    test_amls_bounded_union), so data distribution = truncated
    Gaussian on ``||z|| <= q``."""

    def inverse(self, z, **_kw):
        return z

    def forward(self, y, **_kw):
        return y

    def eval(self):
        return self

    def to(self, *_args, **_kw):
        return self


def _push_identity(dim, shift):
    del dim, shift
    return _IdentityFlow()


def _mk_halfspaces(dim):
    # U_j = {y : y_j >= y_0}  (competitor j reaches coordinate 0),
    # encoded as G y <= g with G = (e_0 - e_j), g = 0... phi convention
    # in the repo: phi_halfspace = max_i (G_i y - g_i), unsafe iff <= 0.
    hss = []
    for j in range(1, dim):
        G = np.zeros((1, dim))
        G[0, 0] = 1.0
        G[0, j] = -1.0
        hss.append(HalfSpace(G, np.zeros(1)))
    return hss


_KW = dict(
    q=2.0,
    n_samples_per_level=200,
    quantile=0.25,
    max_levels=8,
    n_mcmc_steps=4,
    mcmc_step_size=0.3,
    beta=0.001,
    seed=7,
    n_ode_steps=4,
    device='cpu',
)


def test_union_delegation_bit_identical():
    dim = 6
    flow = _push_identity(dim, 0.0)
    hss = _mk_halfspaces(dim)

    r_union = amls_bounded_estimate_union_mass(flow, hss, **_KW)

    hs_t = [
        (torch.from_numpy(np.asarray(h.G, dtype=np.float64).astype(
            np.float32)),
         torch.from_numpy(np.asarray(h.g, dtype=np.float64).flatten(
         ).astype(np.float32)))
        for h in hss
    ]
    r_phi = amls_bounded_estimate_phi_mass(
        flow, lambda y: _phi_union_torch(y, hs_t), dim, **_KW)

    assert r_union.pi_hat == r_phi.pi_hat
    assert r_union.pi_upper == r_phi.pi_upper
    assert r_union.levels_used == r_phi.levels_used
    assert r_union.final_unsafe_count == r_phi.final_unsafe_count
    assert r_union.detected_unsafe == r_phi.detected_unsafe
    assert r_union.final_phi == r_phi.final_phi
    np.testing.assert_array_equal(r_union.worst_y, r_phi.worst_y)


def _top_k_phi(k, c=0):
    def phi(y):
        comp = torch.cat([y[:, :c], y[:, c + 1:]], dim=1)
        d = y[:, c].unsqueeze(1) - comp
        return d.kthvalue(k, dim=1).values
    return phi


def test_topk_phi_detects_when_reachable():
    # Standard normal ball q=3 around 0: coordinate 0 beats 4 others
    # only ~1/5 of the time, so "2 competitors >= y_0" has large mass.
    dim = 5
    flow = _push_identity(dim, 0.0)
    r = amls_bounded_estimate_phi_mass(flow, _top_k_phi(2), dim, **_KW)
    assert r.detected_unsafe
    assert r.pi_hat > 0.01


def test_topk_phi_certifies_when_unreachable():
    # phi shifted by a large margin: y_0 + 100 minus competitors —
    # inside ||z|| <= 2 no point has 2 competitors reaching y_0 + 100.
    dim = 5
    flow = _push_identity(dim, 0.0)

    def phi(y):
        return _top_k_phi(2)(y) + 100.0

    r = amls_bounded_estimate_phi_mass(flow, phi, dim, **_KW)
    assert not r.detected_unsafe
    assert r.pi_upper < 1e-3


def test_topk_phi_matches_bruteforce_indicator():
    # kthvalue margin sign must agree with the brute-force count of
    # competitors at-or-above y_c on random points.
    g = torch.Generator().manual_seed(3)
    y = torch.randn(512, 8, generator=g)
    for k in (1, 3, 5):
        phi = _top_k_phi(k)(y)
        count = (y[:, 1:] >= y[:, [0]]).sum(dim=1)
        np.testing.assert_array_equal(
            (phi <= 0).numpy(), (count >= k).numpy())


def test_dim_mismatch_still_raises():
    dim = 4
    flow = _push_identity(dim, 0.0)
    bad = _mk_halfspaces(dim) + _mk_halfspaces(dim + 1)[:1]
    with pytest.raises(ValueError, match='share input dim'):
        amls_bounded_estimate_union_mass(flow, bad, **_KW)
