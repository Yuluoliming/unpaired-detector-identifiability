# -*- coding: utf-8 -*-
"""The placeholder model reproduces the golden per-cell medians and widths.

Two levels are checked:
1. the lookup table equals tests/golden/golden_values.json (exact, rtol 1e-6);
2. sampling 1e5 draws at each cell centre reproduces the same med / sigma68
   within 5 standard errors.

Standard errors for n = 1e5 normal draws with width sigma:
    se(median)  = sqrt(pi/2) * sigma / sqrt(n) = 1.2533 * sigma / sqrt(n)
    se(sigma68) = (sqrt(2)/2) * sqrt(p(1-p)) / (sqrt(n) * phi(z_p)) with p = 0.16,
                  z_p = norm.ppf(0.16) = -0.99446 and phi(z_p) = 0.24437
A 5-se acceptance window corresponds to a two-sided tail probability of about 6e-7.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import norm

from otus_fastsim.models.stub_gauss import rk_cells

N_DRAWS = 100_000
SIGMAS = 5.0

_GOLDEN = json.loads(
    (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\tests\otus_fastsim") / "golden" / "golden_values.json").read_text(
        encoding="utf-8"
    )
)
_GOLDEN_CELLS, _REFERENCE = rk_cells(_GOLDEN)
_CELLS = sorted(_GOLDEN_CELLS, key=lambda c: c["cell"])
_GOLDEN_CELLS_CUT_A, _ = rk_cells(_GOLDEN, sample_key="pass_dxy_all")
_CELLS_CUT_A = sorted(_GOLDEN_CELLS_CUT_A, key=lambda c: c["cell"])


def _centre(cell: dict) -> tuple[float, float]:
    pt = 0.5 * (cell["pt_range"][0] + cell["pt_range"][1])
    eta = 0.5 * (cell["eta_range"][0] + cell["eta_range"][1])
    return pt, eta


def _se_median(sigma: float, n: int) -> float:
    return math.sqrt(math.pi / 2.0) * sigma / math.sqrt(n)


def _se_sigma68(n: int) -> float:
    p = 0.16
    z_p = norm.ppf(p)
    return 0.5 * math.sqrt(2.0) * math.sqrt(p * (1.0 - p)) / (math.sqrt(n) * norm.pdf(z_p))


def test_table_equals_golden(stub_model):
    med = stub_model.med.detach().numpy()
    sig = stub_model.sigma68.detach().numpy()
    assert np.allclose(med, [c["med"] for c in _CELLS], rtol=1e-6, atol=0.0)
    assert np.allclose(sig, [c["sigma68"] for c in _CELLS], rtol=1e-6, atol=0.0)


def _check_sampled(cell: dict, model) -> None:
    pt, eta = _centre(cell)
    rng = np.random.default_rng(20261106 + cell["cell"])
    z = rng.standard_normal((N_DRAWS, 3)).astype(np.float32)
    pt_t = torch.full((N_DRAWS,), pt, dtype=torch.float32)
    eta_t = torch.full((N_DRAWS,), eta, dtype=torch.float32)
    r_k = model.residual_rk(pt_t, eta_t, torch.from_numpy(z)).numpy().astype(np.float64)

    med = float(np.median(r_k))
    q16, q84 = np.percentile(r_k, [16.0, 84.0])
    sigma68 = 0.5 * (float(q84) - float(q16))

    sigma = float(cell["sigma68"])
    assert abs(med - float(cell["med"])) <= SIGMAS * _se_median(sigma, N_DRAWS) + 1e-12
    assert abs(sigma68 - sigma) <= SIGMAS * _se_sigma68(N_DRAWS) * sigma + 1e-12


@pytest.mark.parametrize("cell", _CELLS, ids=[str(c["cell"]) for c in _CELLS])
def test_sampled_statistics_match_golden(cell, stub_model):
    _check_sampled(cell, stub_model)


@pytest.mark.parametrize("cell", _CELLS_CUT_A, ids=[str(c["cell"]) for c in _CELLS_CUT_A])
def test_cut_a_sampled_statistics_match_golden(cell, stub_model_cut_a):
    _check_sampled(cell, stub_model_cut_a)


def test_cut_a_table_equals_golden(stub_model_cut_a):
    med = stub_model_cut_a.med.detach().numpy()
    sig = stub_model_cut_a.sigma68.detach().numpy()
    assert np.allclose(med, [c["med"] for c in _CELLS_CUT_A], rtol=1e-6, atol=0.0)
    assert np.allclose(sig, [c["sigma68"] for c in _CELLS_CUT_A], rtol=1e-6, atol=0.0)
