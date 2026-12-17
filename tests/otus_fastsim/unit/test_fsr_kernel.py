# -*- coding: utf-8 -*-
"""Unit tests for the U3 FSR kernel (truth/fsr_kernel.py)."""
from __future__ import annotations

import os

import numpy as np
import pytest
from scipy.stats import ks_2samp

from otus_fastsim.truth import fsr_kernel as fk
from otus_fastsim.truth.rebuild import M_MU, muons_from_kinematics


def _pair(pt=1.5, eta=0.2, phi=0.0, mass=M_MU):
    """A mu+ mu- pair in four-vector (e, px, py, pz) arrays of shape (2, 4)."""
    m1 = muons_from_kinematics(pt, eta, phi, mass)
    m2 = muons_from_kinematics(pt, -eta, phi + np.pi, mass)
    v1 = np.stack([m1["e"], m1["px"], m1["py"], m1["pz"]], axis=-1)
    v2 = np.stack([m2["e"], m2["px"], m2["py"], m2["pz"]], axis=-1)
    return v1, v2


def _kernel(spreads=(1e-4, 0.10, 0.35), n=20000, seed=11):
    """Toy kernel with very different x distributions in the three pT bins."""
    rng = np.random.default_rng(seed)
    bins = []
    for s in spreads:
        bins.append(dict(
            x1=1.0 - rng.exponential(s, n), dth1=rng.exponential(0.05, n),
            dphi1=rng.uniform(-np.pi, np.pi, n),
            x2=1.0 - rng.exponential(s, n), dth2=rng.exponential(0.05, n),
            dphi2=rng.uniform(-np.pi, np.pi, n),
            weight=np.ones(n)))
    return fk.FsrKernel(bins)


def test_edges_and_bins():
    assert fk.edges_pt().tolist()[:-1] == [0.0, 8.0, 15.0]
    assert np.isinf(fk.edges_pt()[-1])
    assert fk.bins_of(np.array([0.0, 7.99, 8.0, 14.99, 15.0, 100.0])).tolist() == [0, 0, 1, 1, 2, 2]


def test_identity_entries_leave_pair_unchanged():
    k = _kernel()
    mu1, mu2 = _pair()
    n = 5
    ent = np.zeros((n, 6))
    ent[:, 0] = 1.0
    ent[:, 3] = 1.0
    ent[:, 2] = np.linspace(-3.0, 3.0, n)
    ent[:, 5] = np.linspace(3.0, -3.0, n)
    o1, o2 = k.apply_entries(np.repeat(mu1, n, axis=0), np.repeat(mu2, n, axis=0), ent)
    assert np.allclose(o1, np.repeat(mu1, n, axis=0), atol=1e-12)
    assert np.allclose(o2, np.repeat(mu2, n, axis=0), atol=1e-12)


def test_identity_for_moving_pair_and_degenerate_axis():
    k = _kernel()
    # moving pair: pT = 8 GeV, rapidity ~ 1
    mu1, mu2 = _pair(pt=4.0, eta=1.0, phi=0.7)
    n = 3
    ent = np.zeros((n, 6))
    ent[:, 0] = 1.0
    ent[:, 3] = 1.0
    o1, o2 = k.apply_entries(np.repeat(mu1, n, axis=0), np.repeat(mu2, n, axis=0), ent)
    assert np.allclose(o1, np.repeat(mu1, n, axis=0), atol=1e-12)
    # degenerate reference axis: pair at rest, muons along the lab z axis
    p = 1.5
    e = np.sqrt(p * p + M_MU ** 2)
    a = np.array([[e, 0.0, 0.0, p]])
    b = np.array([[e, 0.0, 0.0, -p]])
    oa, ob = k.apply_entries(a, b, np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]))
    assert np.all(np.isfinite(oa)) and np.all(np.isfinite(ob))
    assert np.allclose(oa, a, atol=1e-12)


def test_x_recovered_exactly_and_energy_loss_matches_kernel():
    k = _kernel(n=200000)
    mu1, mu2 = _pair()
    n = 100000
    rng = np.random.default_rng(3)
    ent = k.sample(5.0, size=n, rng=rng)
    o1, o2 = k.apply_entries(np.repeat(mu1, n, axis=0), np.repeat(mu2, n, axis=0), ent)
    P = np.repeat((mu1 + mu2), n, axis=0)
    beta = P[:, 1:4] / P[:, 0][:, None]
    b2 = np.sum(beta * beta, axis=1)
    gamma = 1.0 / np.sqrt(1.0 - b2)
    r1 = fk._boost(o1, beta, gamma, -1.0)
    r2 = fk._boost(o2, beta, gamma, -1.0)
    b1 = fk._boost(np.repeat(mu1, n, axis=0), beta, gamma, -1.0)
    b2v = fk._boost(np.repeat(mu2, n, axis=0), beta, gamma, -1.0)
    x1 = np.linalg.norm(r1[:, 1:4], axis=1) / np.linalg.norm(b1[:, 1:4], axis=1)
    x2 = np.linalg.norm(r2[:, 1:4], axis=1) / np.linalg.norm(b2v[:, 1:4], axis=1)
    assert np.allclose(x1, ent[:, 0], atol=1e-10)
    assert np.allclose(x2, ent[:, 3], atol=1e-10)
    # energy loss 1 - E_after/E_before in the pair rest frame is sqrt(x^2 p^2 + m^2)/sqrt(p^2 + m^2),
    # i.e. NOT exactly 1 - x for massive muons; check the shape against a second independent draw
    loss1 = 1.0 - r1[:, 0] / b1[:, 0]
    ent2 = k.sample(5.0, size=n, rng=np.random.default_rng(17))
    o1b, _ = k.apply_entries(np.repeat(mu1, n, axis=0), np.repeat(mu2, n, axis=0), ent2)
    r1b = fk._boost(o1b, beta, gamma, -1.0)
    loss2 = 1.0 - r1b[:, 0] / b1[:, 0]
    # distribution checks against independent kernel draws (task book: KS p > 0.01)
    ref = k.sample(5.0, size=n, rng=np.random.default_rng(4))[:, 0]
    assert ks_2samp(x1, ref).pvalue > 0.01
    assert ks_2samp(loss1, loss2).pvalue > 0.01
    assert abs(np.mean(1.0 - x1) - np.mean(1.0 - ent[:, 0])) < 1e-9
    assert abs(np.mean(1.0 - x2) - np.mean(1.0 - ent[:, 3])) < 1e-9


def test_sample_uses_the_requested_pt_bin():
    k = _kernel(spreads=(1e-4, 0.10, 0.35), n=20000)
    rng = np.random.default_rng(5)
    n = 20000
    for pt, mean_loss, tol in ((5.0, 1e-4, 5e-5), (10.0, 0.10, 0.01), (20.0, 0.35, 0.02)):
        ent = k.sample(pt, size=n, rng=rng)
        assert abs(np.mean(1.0 - ent[:, 0]) - mean_loss) < tol
    # array-valued pT: one bin per entry
    ent = k.sample(np.array([5.0, 5.0, 10.0, 20.0]), size=4, rng=rng)
    assert ent.shape == (4, 6)


def test_variants_and_n_eff(tmp_path):
    rng = np.random.default_rng(7)
    n = 1000
    npz = {}
    for b in range(3):
        x = 1.0 - rng.exponential(0.1 * (b + 1), n)
        for f in fk.FIELDS:
            npz["443__onia_bin%d_%s" % (b, f)] = x if f.startswith("x") else np.zeros(n)
        npz["443__onia_bin%d_weight" % b] = np.ones(n) * (b + 1)
    path = os.path.join(str(tmp_path), "k.npz")
    np.savez_compressed(path, **npz)
    nom = fk.load(path, state="jpsi", variant="nominal")
    assert nom.n_eff().shape == (3,)
    assert np.allclose(nom.n_eff(), [n, n, n])
    single = fk.load(path, state="jpsi", variant="single")
    assert len(single.bins) == 1
    assert single.sample(5.0, size=3, rng=rng).shape == (3, 6)
    with pytest.raises(KeyError):
        fk.load(path, state="jpsi", variant="noMPI")


@pytest.mark.skipif(not os.path.exists(fk.kernel_path()), reason="U3 kernel file not built")
def test_real_kernel_file_loads_and_applies():
    k = fk.load(state="jpsi")
    assert len(k.bins) == 3
    assert np.all(k.n_eff() > 0)
    mu1, mu2 = _pair()
    n = 1000
    rng = np.random.default_rng(1)
    o1, o2 = k.apply(np.repeat(mu1, n, axis=0), np.repeat(mu2, n, axis=0), 5.0, rng=rng)
    assert np.all(np.isfinite(o1)) and np.all(np.isfinite(o2))
    # applied muons are on shell with the muon mass
    for v in (o1, o2):
        m = np.sqrt(np.maximum(v[:, 0] ** 2 - np.sum(v[:, 1:4] ** 2, axis=1), 0.0))
        assert np.allclose(m, M_MU, rtol=1e-9)
