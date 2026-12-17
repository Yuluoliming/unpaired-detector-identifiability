# -*- coding: utf-8 -*-
"""Unit tests for the closure chain accumulators."""
from __future__ import annotations

import numpy as np

from otus_fastsim.anchors import fit
from otus_fastsim.closure import chains


def test_window_edges_match_fit_windows():
    e = chains.window_edges("jpsi")
    assert e.size == 1901
    assert e[0] == 2.60 and abs(e[-1] - 3.55) < 1e-12
    z = chains.window_edges("z")
    assert z.size == 2001 and z[0] == 70.0


def test_accumulator_bins_and_multiplicity_linearity():
    acc = chains.ChainAccumulator("jpsi", n_cells=20)
    rng = np.random.default_rng(7)
    m = rng.uniform(2.6, 3.55, 200)
    cell = rng.integers(0, 4, 200)
    ev = np.repeat(np.arange(50), 4)
    w = np.ones(200)
    acc.add(m, cell, w, ev)
    h = acc.histogram()
    assert h.shape == (20, 1900)
    assert h.sum() == 200
    edges = chains.window_edges("jpsi")
    expect = np.histogram(m[cell == 1], bins=edges)[0]
    assert np.array_equal(h[1], expect)
    mult = np.full(50, 2.0)
    assert np.allclose(acc.histogram(mult), 2.0 * h)
    assert np.allclose(acc.sumw2_histogram(), h * 1.0)
    # out-of-window and out-of-grid entries are dropped
    acc.add(np.array([3.9, 3.0]), np.array([1, -1]), np.ones(2), np.zeros(2, int))
    assert acc.finish()["global_bin"].size == 200


def test_run_b0_chain_acceptance_and_determinism():
    rng = np.random.default_rng(11)
    n = 300
    pt1 = rng.uniform(4.0, 20.0, n)
    pt2 = rng.uniform(4.0, 20.0, n)
    eta1 = rng.uniform(-2.2, 2.2, n)
    eta2 = rng.uniform(-2.2, 2.2, n)
    phi1 = rng.uniform(-np.pi, np.pi, n)
    phi2 = rng.uniform(-np.pi, np.pi, n)
    q1 = np.where(rng.random(n) < 0.5, 1, -1)
    q2 = -q1
    w = np.ones(n)
    model = None
    a1 = chains.run_b0_chain(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, w,
                             n_os=2, rng=np.random.default_rng(3), model=model,
                             regions=("jpsi",), chunk=128)
    a2 = chains.run_b0_chain(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, w,
                             n_os=2, rng=np.random.default_rng(3), model=model,
                             regions=("jpsi",), chunk=128)
    h1 = a1["jpsi"].histogram()
    h2 = a2["jpsi"].histogram()
    assert np.array_equal(h1, h2)
    assert h1.sum() <= 2 * n
    # a fraction of the copies must be accepted for this toy sample
    assert h1.sum() > 0
