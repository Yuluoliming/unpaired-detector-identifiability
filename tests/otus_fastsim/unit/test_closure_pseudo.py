# -*- coding: utf-8 -*-
"""Unit tests for the U6 closure helper machinery."""
from __future__ import annotations

import numpy as np
import pytest

from otus_fastsim.closure import pseudo


def _toy_truth(n=500, seed=20261107):
    rng = np.random.default_rng(seed)
    pt = rng.uniform(5.0, 30.0, n)
    eta = rng.uniform(-2.2, 2.2, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    q = np.where(rng.random(n) < 0.5, 1, -1)
    return pt, eta, phi, q


def test_iter_b0_copies_shapes_and_determinism():
    model = pseudo.load_b0()
    pt, eta, phi, q = _toy_truth(400)
    rng1 = np.random.default_rng(20271401)
    chunks1 = list(pseudo.iter_b0_copies(pt, eta, phi, q, n_os=3, rng=rng1,
                                        model=model, chunk=150))
    assert [c["pt"].size for c in chunks1] == [450, 450, 300]
    cat = {k: np.concatenate([c[k] for c in chunks1]) for k in
           ("truth_index", "copy_index", "pt", "eta", "phi", "q", "flags")}
    assert cat["pt"].size == 400 * 3
    assert np.array_equal(np.unique(cat["truth_index"]), np.arange(400))
    assert np.array_equal(np.unique(cat["copy_index"]), np.arange(3))
    assert np.array_equal(cat["q"], q[cat["truth_index"]])
    assert cat["flags"].dtype == np.uint8
    # same seed -> identical copies; different seed -> different
    rng2 = np.random.default_rng(20271401)
    chunks2 = list(pseudo.iter_b0_copies(pt, eta, phi, q, n_os=3, rng=rng2,
                                        model=model, chunk=150))
    cat2 = np.concatenate([c["pt"] for c in chunks2])
    assert np.array_equal(cat["pt"], cat2)
    rng3 = np.random.default_rng(20271402)
    cat3 = np.concatenate([c["pt"] for c in
                           pseudo.iter_b0_copies(pt, eta, phi, q, n_os=3, rng=rng3,
                                                 model=model, chunk=150)])
    assert not np.array_equal(cat["pt"], cat3)


def test_acceptance_mask():
    pt1 = np.array([5.0, 3.4, 5.0, 5.0])
    eta1 = np.array([0.0, 0.0, 2.5, 0.0])
    pt2 = np.array([5.0, 5.0, 5.0, 3.0])
    eta2 = np.array([0.0, 0.0, 0.0, 0.0])
    mask = pseudo.acceptance_mask(pt1, eta1, pt2, eta2)
    assert mask.tolist() == [True, False, False, False]


def test_bootstrap_multiplicities():
    rng = np.random.default_rng(20271501)
    mult = pseudo.bootstrap_multiplicities(1000, rng)
    assert mult.size == 1000
    assert mult.sum() == 1000
    assert mult.mean() == pytest.approx(1.0, abs=0.05)
    assert pseudo.bootstrap_multiplicities(0, rng).size == 0
    with pytest.raises(ValueError):
        pseudo.bootstrap_multiplicities(-1, rng)


def test_hist_and_merge():
    edges = np.array([0.0, 1.0, 2.0, 3.0])
    h1 = pseudo.hist_1d([0.2, 0.7, 2.5], [1.0, 2.0, 3.0], edges)
    assert h1.tolist() == [3.0, 0.0, 3.0]
    h2 = pseudo.hist_1d([1.5], [4.0], edges)
    assert pseudo.merge_hists([h1, h2]).tolist() == [3.0, 4.0, 3.0]
    with pytest.raises(ValueError):
        pseudo.merge_hists([])
