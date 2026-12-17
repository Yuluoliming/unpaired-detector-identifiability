# -*- coding: utf-8 -*-
"""Unit tests for the closure comparison layer."""
from __future__ import annotations

import numpy as np

from otus_fastsim.closure import chains, compare


def _make_acc(region="jpsi", seed=5, n=4000, cell=5):
    rng = np.random.default_rng(seed)
    m = rng.normal(3.092, 0.032, n)
    m = m[(m > 2.6) & (m < 3.55)]
    acc = chains.ChainAccumulator(region)
    acc.add(m, np.full(m.size, cell), np.ones(m.size), np.arange(m.size))
    return acc


def test_cell_ids_and_peak_width():
    assert len(compare.cell_ids("jpsi")) == 12
    assert len(compare.cell_ids("z")) == 8
    acc = _make_acc()
    r = compare.fit_accumulator(acc, "jpsi", alpha=1.5, n=5.0, cell=5)
    assert r.converged
    mu, sig = compare.peak_width(r, "jpsi")
    assert abs(mu - 3.092) < 0.005 and 0.02 < sig < 0.05


def test_compare_identical_is_zero():
    a = _make_acc()
    b = _make_acc()
    ra = compare.fit_accumulator(a, "jpsi", alpha=1.5, n=5.0, cell=5)
    rb = compare.fit_accumulator(b, "jpsi", alpha=1.5, n=5.0, cell=5)
    d = compare.compare_fits(ra, rb, "jpsi")
    assert abs(d["rel_mu_pct"]) < 1e-9
    assert abs(d["rel_sigma_pct"]) < 1e-9


def test_bootstrap_compare_shapes():
    a = _make_acc(seed=1, n=3000)
    b = _make_acc(seed=2, n=3000)
    out = compare.bootstrap_compare(a, b, "jpsi", n_events=3000, alpha=1.5,
                                    n=5.0, n_boot=2, seed=7,
                                    cells=[5], include_cells=True)
    assert out["n_boot"] == 2
    assert out["merged"]["n_ok"] >= 1
    assert "5" in out["cells"]
