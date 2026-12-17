# -*- coding: utf-8 -*-
"""Unit tests for the exact-mass truth rebuild (T8a U0.2).

Acceptance criteria from the task book:
  * rebuilt pair mass equals the target mass (<= 1e-9 GeV);
  * the pair velocity beta is unchanged (<= 1e-12);
  * the rest-frame decay direction is unchanged (<= 1e-12).

The boost used to *check* the rest-frame direction is written independently
of `rebuild._boost4` (explicit 4x4 Lorentz matrix) so that the test is not
circular.
"""
from __future__ import annotations

import numpy as np
import pytest

from otus_fastsim.truth import rebuild as rb

MASS_TOL = 1e-9
BETA_TOL = 1e-12
ANGLE_TOL = 1e-12

REGION_PAIRS = [
    ("jpsi", (3.5, 200.0)),
    ("ups1s", (5.0, 60.0)),
    ("z", (70.0, 110.0)),
]


def _random_pairs(n, seed, pt_range, eta_max=2.4):
    rng = np.random.default_rng(seed)
    pt1 = rng.uniform(*pt_range, n)
    pt2 = rng.uniform(*pt_range, n)
    eta1 = rng.uniform(-eta_max, eta_max, n)
    eta2 = rng.uniform(-eta_max, eta_max, n)
    phi1 = rng.uniform(-np.pi, np.pi, n)
    phi2 = rng.uniform(-np.pi, np.pi, n)
    q1 = rng.choice([-1, 1], n).astype(np.int8)
    q2 = -q1
    return pt1, eta1, phi1, q1, pt2, eta2, phi2, q2


def _pvec(mu):
    return np.stack([mu["px"], mu["py"], mu["pz"]], axis=-1)


def _beta_of(mu1, mu2):
    P = _pvec(mu1) + _pvec(mu2)
    e = mu1["e"] + mu2["e"]
    return P / np.maximum(e, 1e-12)[..., None]


def _lorentz_matrix(beta):
    """Independent 4x4 boost matrix for one velocity, built from formulas."""
    b2 = float((beta ** 2).sum())
    gamma = 1.0 / np.sqrt(1.0 - b2)
    M = np.eye(4)
    M[0, 0] = gamma
    M[0, 1:] = -gamma * beta
    M[1:, 0] = -gamma * beta
    M[1:, 1:] += ((gamma - 1.0) / b2) * np.outer(beta, beta)
    return M


def _to_rest_frame_independent(mu, beta):
    """Boost one muon into the pair rest frame with the explicit matrix."""
    v = np.array([mu["e"], mu["px"], mu["py"], mu["pz"]])
    return _lorentz_matrix(beta) @ v


@pytest.mark.parametrize("region,pt_range", REGION_PAIRS)
def test_mass_equals_target(region, pt_range):
    m0 = rb.MASSES[region]
    kin = _random_pairs(500, seed=20261107 + hash(region) % 1000, pt_range=pt_range)
    out = rb.rebuild_pairs(*kin, m0)
    assert out["mass_dev"] <= MASS_TOL
    assert np.max(np.abs(out["m"] - m0)) <= MASS_TOL


@pytest.mark.parametrize("region,pt_range", REGION_PAIRS)
def test_pair_velocity_invariant(region, pt_range):
    m0 = rb.MASSES[region]
    kin = _random_pairs(500, seed=777, pt_range=pt_range)
    mu1 = rb.muons_from_kinematics(kin[0], kin[1], kin[2])
    mu2 = rb.muons_from_kinematics(kin[4], kin[5], kin[6])
    n1, n2 = rb.rebuild_at_mass_4vec(kin[0], kin[1], kin[2], kin[4], kin[5], kin[6], m0)
    b_before = _beta_of(mu1, mu2)
    b_after = _beta_of(n1, n2)
    assert np.max(np.abs(b_after - b_before)) <= BETA_TOL


@pytest.mark.parametrize("region,pt_range", REGION_PAIRS)
def test_rest_frame_direction_invariant(region, pt_range):
    m0 = rb.MASSES[region]
    kin = _random_pairs(300, seed=4242, pt_range=pt_range)
    mu1 = rb.muons_from_kinematics(kin[0], kin[1], kin[2])
    mu2 = rb.muons_from_kinematics(kin[4], kin[5], kin[6])
    n1, n2 = rb.rebuild_at_mass_4vec(kin[0], kin[1], kin[2], kin[4], kin[5], kin[6], m0)
    beta = _beta_of(mu1, mu2)
    for a, b in ((mu1, n1), (mu2, n2)):
        worst = 0.0
        for i in range(a["e"].size):
            va = _to_rest_frame_independent(
                {k: np.asarray(a[k])[i] for k in ("px", "py", "pz", "e")}, beta[i]
            )
            vb = _to_rest_frame_independent(
                {k: np.asarray(b[k])[i] for k in ("px", "py", "pz", "e")}, beta[i]
            )
            ua = va[1:] / np.linalg.norm(va[1:])
            ub = vb[1:] / np.linalg.norm(vb[1:])
            worst = max(worst, float(np.linalg.norm(ua - ub)))
        assert worst <= ANGLE_TOL


@pytest.mark.parametrize("region", ["jpsi", "ups1s", "z"])
def test_idempotent_at_target_mass(region):
    """A pair already at m0 must come back unchanged."""
    m0 = rb.MASSES[region]
    kin = _random_pairs(200, seed=99, pt_range=(10.0, 80.0))
    mu1, mu2 = rb.rebuild_at_mass_4vec(kin[0], kin[1], kin[2], kin[4], kin[5], kin[6], m0)
    n1, n2 = rb.rescale_mass_4vec(mu1, mu2, m0)
    # relative tolerance: at the Z the per-muon |p| reaches ~1e2 GeV and the
    # round trip loses ~4e-12 relative to the boost round-off, i.e. ~1e-9 GeV
    # absolute -- still far below the 1e-9 GeV *mass* criterion of the task book.
    for a, b in ((mu1, n1), (mu2, n2)):
        for k in ("px", "py", "pz", "e"):
            a_k = np.asarray(a[k])
            b_k = np.asarray(b[k])
            assert np.allclose(b_k, a_k, rtol=1e-10, atol=1e-9)


def test_pair_pt_scales_with_mass():
    """Documented behaviour: pair pT scales by m0/m, y and phi are unchanged."""
    kin = _random_pairs(300, seed=31415, pt_range=(5.0, 40.0))
    mu1 = rb.muons_from_kinematics(kin[0], kin[1], kin[2])
    mu2 = rb.muons_from_kinematics(kin[4], kin[5], kin[6])
    obs = rb.pair_observables_from_muons(mu1, mu2)
    m0 = rb.MASSES["jpsi"]
    n1, n2 = rb.rescale_mass_4vec(mu1, mu2, m0)
    obs2 = rb.pair_observables_from_muons(n1, n2)
    scale = m0 / obs["m"]
    assert np.allclose(obs2["pt"], obs["pt"] * scale, rtol=1e-9, atol=1e-9)
    assert np.allclose(obs2["y"], obs["y"], atol=1e-9)
    assert np.allclose(rb.wrap_phi(obs2["phi"] - obs["phi"]), 0.0, atol=1e-9)


def test_rebuild_pairs_passes_charges():
    kin = _random_pairs(50, seed=5, pt_range=(5.0, 30.0))
    out = rb.rebuild_pairs(*kin, rb.MASSES["psi2s"])
    assert np.array_equal(out["q1"], kin[3])
    assert np.array_equal(out["q2"], kin[7])
    assert out["pt1"].shape == kin[0].shape


def test_single_event_scalar_input():
    """Scalar inputs are accepted (the arrays must be at least 1d)."""
    n1, n2 = rb.rebuild_at_mass_4vec(10.0, 0.5, 1.0, 8.0, -0.7, -2.0, rb.MASSES["ups1s"])
    m = rb.pair_observables_from_muons(n1, n2)["m"]
    assert np.max(np.abs(m - rb.MASSES["ups1s"])) <= MASS_TOL
