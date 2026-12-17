# -*- coding: utf-8 -*-
"""Unit tests for the U6 embedding chain preprocessing (closure.embedchain)."""
from __future__ import annotations

import numpy as np
import pytest

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.closure.embedchain import embed_pairs, sigma_lookup
from otus_fastsim.truth.rebuild import (
    kin_from_muons,
    mass_of,
    rebuild_at_mass_4vec,
)


def _synthetic(n=4000, mass=3.0969, seed=7, pt_lo=5.0, pt_hi=30.0):
    """Random pair kinematics rebuilt at an exact mass (flat phi opening)."""
    rng = np.random.default_rng(seed)
    pt1 = rng.uniform(pt_lo, pt_hi, n)
    eta1 = rng.uniform(-1.2, 1.2, n)
    phi1 = rng.uniform(-np.pi, np.pi, n)
    pt2 = rng.uniform(pt_lo, pt_hi, n)
    eta2 = rng.uniform(-1.2, 1.2, n)
    phi2 = rng.uniform(-np.pi, np.pi, n)
    mu1, mu2 = rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, mass)
    k1 = kin_from_muons(mu1)
    k2 = kin_from_muons(mu2)
    return k1["pt"], k1["eta"], k1["phi"], k2["pt"], k2["eta"], k2["phi"]


def _sigma_of_cells(cells, value=0.03):
    return {int(c): value for c in np.unique(cells) if c >= 0}


def _cells(pt1, eta1, pt2, eta2):
    grid = cellgrid.assign(pt1, eta1, pt2, eta2)
    return np.where(grid["valid"], grid["cell"], -1)


def test_embed_peak_sideband_jpsi():
    pt1, eta1, phi1, pt2, eta2, phi2 = _synthetic()
    q1 = np.ones_like(pt1)
    q2 = -np.ones_like(pt1)
    cells = _cells(pt1, eta1, pt2, eta2)
    sigma = _sigma_of_cells(cells)
    s = embed_pairs(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, region="jpsi",
                    sigma_by_cell=sigma, rng=np.random.default_rng(11))
    assert s.diag["sideband_weight"] == pytest.approx(-1.0)
    assert s.diag["n_peak"] + s.diag["n_sideband"] == len(s)
    assert np.allclose(s.weight[s.weight > 0], 1.0)
    assert s.rebuild_mass_dev < 1e-8
    assert np.allclose(s.mass_truth, 3.0969, atol=1e-8)
    assert np.all(np.isfinite(s.truth_pt1)) and np.all(np.isfinite(s.truth_eta1))
    # the peak window is +-3 sigma around the J/psi mass
    assert np.all(np.abs(s.mass_reco[s.weight > 0] - 3.0969) < 3.0 * 0.03 + 1e-9)


def test_embed_z_uses_sampler_and_no_sideband():
    rng = np.random.default_rng(3)
    pt1, eta1, phi1, pt2, eta2, phi2 = _synthetic(
        n=5000, mass=91.1876, seed=4, pt_lo=10.0, pt_hi=120.0)
    q1 = np.ones_like(pt1)
    q2 = -np.ones_like(pt1)
    cells = _cells(pt1, eta1, pt2, eta2)
    sigma = _sigma_of_cells(cells, 1.5)
    calls = {}

    def sampler(rng_, size):
        calls["size"] = size
        return np.full(size, 91.1876)

    s = embed_pairs(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, region="z",
                    sigma_by_cell=sigma, rng=rng, mass_sampler=sampler)
    assert calls["size"] == len(s)
    assert s.diag["sideband_weight"] == 0.0
    assert s.diag["n_sideband"] == 0
    assert np.allclose(s.mass_truth, 91.1876, atol=1e-8)
    assert np.all(s.mass_reco >= 81.0) and np.all(s.mass_reco < 101.0)


def test_embed_requires_mass_sampler_for_z():
    n = 10
    a = np.full(n, 40.0)
    with pytest.raises(ValueError):
        embed_pairs(a, np.zeros(n), np.zeros(n), np.ones(n),
                    a, np.zeros(n), np.zeros(n), -np.ones(n),
                    region="z", sigma_by_cell=1.5,
                    rng=np.random.default_rng(1))


def test_deterministic_subsample_scales_sideband():
    pt1, eta1, phi1, pt2, eta2, phi2 = _synthetic(n=20000)
    q1 = np.ones_like(pt1)
    q2 = -np.ones_like(pt1)
    cells = _cells(pt1, eta1, pt2, eta2)
    keys = np.arange(pt1.size)
    s = embed_pairs(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, region="jpsi",
                    sigma_by_cell=_sigma_of_cells(cells),
                    rng=np.random.default_rng(5), max_pairs=50,
                    event_keys=keys)
    for info in s.diag["cells"].values():
        assert info["n_peak_kept"] <= 50
    for cell, info in s.diag["cells"].items():
        m = (s.cell == int(cell)) & (s.weight < 0)
        if np.any(m):
            assert np.allclose(s.weight[m], -info["peak_scale"])


def test_sigma_lookup_rejects_missing_cell():
    with pytest.raises(ValueError):
        sigma_lookup({0: 0.03, 1: 0.03}, np.array([0, 1, 2]))


def test_identity_fsr_is_noop():
    class Identity:
        def apply(self, mu1, mu2, onia_pt, rng, variant="nominal"):
            return mu1, mu2

    pt1, eta1, phi1, pt2, eta2, phi2 = _synthetic(n=500)
    q1 = np.ones_like(pt1)
    q2 = -np.ones_like(pt1)
    sigma = _sigma_of_cells(_cells(pt1, eta1, pt2, eta2))
    s0 = embed_pairs(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, region="jpsi",
                     sigma_by_cell=sigma, rng=np.random.default_rng(9))
    s1 = embed_pairs(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, region="jpsi",
                     sigma_by_cell=sigma, rng=np.random.default_rng(9),
                     fsr=Identity())
    assert s0.diag["n_selected"] == s1.diag["n_selected"]
    assert np.array_equal(s0.event_index, s1.event_index)
    assert np.allclose(s0.mass_truth, s1.mass_truth)
