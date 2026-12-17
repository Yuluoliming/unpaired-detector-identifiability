# -*- coding: utf-8 -*-
"""The placeholder model: grid lookup, flags and dtypes."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from otus_fastsim import validity as V
from otus_fastsim.models.stub_gauss import rk_cells


def _golden_cells(golden: dict) -> list[dict]:
    cells, _reference = rk_cells(golden)
    return sorted(cells, key=lambda c: c["cell"])


def test_table_matches_golden(stub_model, golden):
    cells = _golden_cells(golden)
    med = stub_model.med.detach().numpy()
    sig = stub_model.sigma68.detach().numpy()
    assert med.shape == (20,)
    assert np.allclose(med, [c["med"] for c in cells], rtol=1e-6, atol=0.0)
    assert np.allclose(sig, [c["sigma68"] for c in cells], rtol=1e-6, atol=0.0)
    assert stub_model.n_eta_bins == 4
    assert stub_model.n_pt_bins == 5
    assert stub_model.golden_metadata["r_k_variant"] == "pass_dxy_eq_1"


def test_table_matches_cut_a_golden(stub_model_cut_a, golden):
    cells = sorted(rk_cells(golden, sample_key="pass_dxy_all")[0], key=lambda c: c["cell"])
    med = stub_model_cut_a.med.detach().numpy()
    sig = stub_model_cut_a.sigma68.detach().numpy()
    assert np.allclose(med, [c["med"] for c in cells], rtol=1e-6, atol=0.0)
    assert np.allclose(sig, [c["sigma68"] for c in cells], rtol=1e-6, atol=0.0)
    assert stub_model_cut_a.golden_metadata["r_k_variant"] == "pass_dxy_all"


def test_cell_centres_map_to_golden_cell(stub_model, golden):
    for cell in _golden_cells(golden):
        pt = 0.5 * (cell["pt_range"][0] + cell["pt_range"][1])
        eta = 0.5 * (cell["eta_range"][0] + cell["eta_range"][1])
        index = stub_model.cell_index(
            torch.tensor([pt], dtype=torch.float32),
            torch.tensor([eta], dtype=torch.float32),
        )
        assert int(index[0]) == cell["cell"], (pt, eta, cell)


def test_grid_edges_are_half_open(stub_model):
    index = stub_model.cell_index(
        torch.tensor([3.5, 5.0, 8.0, 15.0, 40.0, 200.0], dtype=torch.float32),
        torch.zeros(6),
    )
    assert index.tolist() == [0, 1, 2, 3, 4, 4]


def test_outside_grid_uses_nearest_cell(stub_model):
    index = stub_model.cell_index(
        torch.tensor([1.0, 500.0, 10.0, 10.0], dtype=torch.float32),
        torch.tensor([0.0, 0.0, -3.0, 2.4], dtype=torch.float32),
    )
    assert index.tolist() == [0, 4, 17, 17]


def test_residual_is_linear_in_z(stub_model, golden):
    cells = _golden_cells(golden)
    pt = torch.tensor([20.0], dtype=torch.float32)
    eta = torch.tensor([0.9], dtype=torch.float32)
    cell = int(stub_model.cell_index(pt, eta)[0])
    med = cells[cell]["med"]
    sig = cells[cell]["sigma68"]

    z0 = stub_model.residual_rk(pt, eta, torch.zeros(1, 3))
    assert float(z0[0]) == pytest.approx(med, rel=1e-6, abs=1e-9)
    z1 = stub_model.residual_rk(pt, eta, torch.tensor([[2.0, 0.0, 0.0]], dtype=torch.float32))
    assert float(z1[0]) == pytest.approx(med + 2.0 * sig, rel=1e-6, abs=1e-9)


def test_forward_dtypes_and_identity(stub_model):
    n = 4
    q = torch.tensor([1, -1, 1, -1], dtype=torch.int8)
    pt = torch.tensor([5.0, 10.0, 40.0, 150.0], dtype=torch.float32)
    eta = torch.tensor([0.0, 0.5, -1.0, 2.0], dtype=torch.float32)
    phi = torch.tensor([0.0, 3.0, -3.0, 6.5], dtype=torch.float32)
    z = torch.zeros(n, 3, dtype=torch.float32)
    out = stub_model(q, pt, eta, phi, z)

    assert out["pt_reco"].dtype == torch.float32
    assert out["eta_reco"].dtype == torch.float32
    assert out["phi_reco"].dtype == torch.float32
    assert out["q_reco"].dtype == torch.int8
    assert out["flags"].dtype == torch.uint8
    assert out["q_reco"].tolist() == q.tolist()
    assert out["eta_reco"].tolist() == pytest.approx(eta.tolist(), abs=1e-6)
    r_k = stub_model.residual_rk(pt, eta, z)
    assert torch.allclose(out["pt_reco"], pt / (1.0 + r_k), rtol=1e-6)
    assert float(out["phi_reco"][3]) == pytest.approx(6.5 - 2.0 * np.pi, abs=1e-5)
    assert out["flags"].tolist() == [0, 0, 0, 0]


def test_flags_agree_with_validity_module(stub_model):
    torch.manual_seed(7)
    n = 2000
    pt = torch.distributions.LogNormal(
        torch.tensor(3.2), torch.tensor(1.0)
    ).sample((n,))
    eta = torch.empty(n).uniform_(-3.0, 3.0)
    phi = torch.empty(n).uniform_(-np.pi, np.pi)
    z = torch.randn(n, 3)
    out = stub_model(torch.ones(n, dtype=torch.int8), pt, eta, phi, z)
    expected = V.compute_flags(pt.numpy(), eta.numpy(), r_k=stub_model.residual_rk(pt, eta, z).numpy())
    assert np.array_equal(out["flags"].numpy(), expected)


def test_invalid_convention_sets_bit3(stub_model, golden):
    cells = _golden_cells(golden)
    cell = max(cells, key=lambda c: c["sigma68"])
    pt = torch.tensor([0.5 * (cell["pt_range"][0] + cell["pt_range"][1])], dtype=torch.float32)
    eta = torch.tensor([0.5 * (cell["eta_range"][0] + cell["eta_range"][1])], dtype=torch.float32)
    z0 = (-1.0 - cell["med"]) / cell["sigma68"] - 1.0
    z = torch.tensor([[z0, 0.0, 0.0]], dtype=torch.float32)
    out = stub_model(torch.ones(1, dtype=torch.int8), pt, eta, torch.zeros(1), z)
    assert float(stub_model.residual_rk(pt, eta, z)[0]) <= -1.0
    assert float(out["pt_reco"][0]) == 0.0
    assert int(out["flags"][0]) & 8


def test_deterministic(stub_model):
    args = (
        torch.tensor([1, -1], dtype=torch.int8),
        torch.tensor([5.0, 40.0]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]]),
    )
    a = stub_model(*args)
    b = stub_model(*args)
    for key in a:
        assert torch.equal(a[key], b[key])
