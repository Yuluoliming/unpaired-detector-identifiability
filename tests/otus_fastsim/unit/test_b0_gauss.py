# -*- coding: utf-8 -*-
"""The B0 per-cell Gaussian baseline: parameter table, forward semantics, ONNX parity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from otus_fastsim.models.b0_gauss import (
    B0Gauss,
    COMPONENTS,
    from_params,
    from_params_json,
    load_params,
)


@pytest.fixture(scope="module")
def params_path(repo_root):
    path = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0_gauss_params_v1.json"
    if not path.is_file():
        pytest.skip("B0 parameter table missing (artifacts/b0_gauss_params_v1.json)")
    return path


@pytest.fixture(scope="module")
def params(params_path):
    return load_params(params_path)


@pytest.fixture(scope="module")
def b0(params):
    model = from_params(params)
    model.eval()
    return model


def _batch(pt, eta, q, phi=None, z=None):
    n = len(pt)
    if phi is None:
        phi = [0.0] * n
    if z is None:
        z = [[0.0, 0.0, 0.0]] * n
    return (
        torch.tensor(q, dtype=torch.int8),
        torch.tensor(pt, dtype=torch.float32),
        torch.tensor(eta, dtype=torch.float32),
        torch.tensor(phi, dtype=torch.float32),
        torch.tensor(z, dtype=torch.float32),
    )


def _run(model, *args):
    with torch.no_grad():
        return model(*args)


# --------------------------------------------------------------------- table
def test_table_shape_and_metadata(params, b0):
    grid = params["grid"]
    n_cells = grid["n_cells"]
    assert b0.n_cells == n_cells == 288
    assert b0.n_eta_bins == grid["n_eta_bins"] == 12
    assert b0.n_pt_bins == grid["n_pt_bins"] == 12
    assert b0.grid_summary["outside_index"] == grid["outside_index"] == n_cells
    assert params["components"] == list(COMPONENTS)
    assert params["cut"]["split"] == "train"
    assert len(params["cells"]) == n_cells
    assert len(params["outside"]) == 2
    for suffix in ("rk", "d_eta", "d_phi"):
        assert torch.isfinite(getattr(b0, "med_" + suffix)).all()
        assert torch.isfinite(getattr(b0, "sigma_" + suffix)).all()
    for name in COMPONENTS:
        suffix = "rk" if name == "r_k" else name
        med = getattr(b0, "med_" + suffix).detach().numpy()
        sigma = getattr(b0, "sigma_" + suffix).detach().numpy()
        assert med.shape == (n_cells + 2,)
        assert sigma.shape == (n_cells + 2,)
        assert np.all(sigma >= 0.0)


def test_table_matches_params_json(params, b0):
    n_cells = params["grid"]["n_cells"]
    med = {"r_k": b0.med_rk.detach().numpy(), "d_eta": b0.med_d_eta.detach().numpy(), "d_phi": b0.med_d_phi.detach().numpy()}
    sigma = {"r_k": b0.sigma_rk.detach().numpy(), "d_eta": b0.sigma_d_eta.detach().numpy(), "d_phi": b0.sigma_d_phi.detach().numpy()}
    for record in params["cells"]:
        index = int(record["cell"])
        for name in COMPONENTS:
            assert np.float32(record["params"][name]["med"]) == med[name][index], (record["cell"], name)
            assert np.float32(record["params"][name]["sigma68"]) == sigma[name][index], (record["cell"], name)
    for record in params["outside"]:
        index = n_cells + (0 if int(record["q"]) == 1 else 1)
        for name in COMPONENTS:
            assert np.float32(record["params"][name]["med"]) == med[name][index]
            assert np.float32(record["params"][name]["sigma68"]) == sigma[name][index]


def test_merged_cells_share_group_statistics(params, b0):
    groups = params["merge_rule"]["groups"]
    assert params["merge_rule"]["n_merges"] == len(groups) == 24
    for group in groups:
        cells = [int(cell) for cell in group["merged_cells"]]
        assert len(cells) >= 2
        for name in COMPONENTS:
            suffix = "rk" if name == "r_k" else name
            table = getattr(b0, "med_" + suffix).detach()
            for cell in cells[1:]:
                assert table[cell].item() == table[cells[0]].item(), (group, name)


def test_cell_lookup_matches_frozen_formula(params, b0):
    for record in params["cells"]:
        eta_mid = 0.5 * (record["eta_range"][0] + record["eta_range"][1])
        pt_mid = 0.5 * (record["pt_range"][0] + record["pt_range"][1])
        q = int(record["q"])
        index = b0.cell_index(
            torch.tensor([pt_mid], dtype=torch.float32),
            torch.tensor([eta_mid], dtype=torch.float32),
            torch.tensor([q], dtype=torch.int8),
        )
        assert int(index[0]) == int(record["cell"]), record


def test_grid_boundaries_and_outside_bucket(b0):
    pt = torch.tensor([3.5, 3.4999, 199.999, 200.0, 2.0, 300.0], dtype=torch.float32)
    eta = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 2.5], dtype=torch.float32)
    q = torch.tensor([1, 1, 1, 1, 1, -1], dtype=torch.int8)
    index = b0.cell_index(pt, eta, q).tolist()
    # half-open pT bins: 3.5 enters bin 0, 200.0 is outside, 3.4999/2.0 are outside
    assert index == [0, 288, 22, 288, 288, 289]
    # eta = 0.2 exactly enters eta_bin 1; pt = 10 is in pt_bin 3
    edge = b0.cell_index(
        torch.tensor([10.0], dtype=torch.float32),
        torch.tensor([0.2], dtype=torch.float32),
        torch.tensor([1], dtype=torch.int8),
    )
    assert int(edge[0]) == (1 * 12 + 3) * 2
    # |eta| = 2.3999 stays inside eta_bin 11
    near = b0.cell_index(
        torch.tensor([10.0], dtype=torch.float32),
        torch.tensor([-2.3999], dtype=torch.float32),
        torch.tensor([1], dtype=torch.int8),
    )
    assert int(near[0]) == (11 * 12 + 3) * 2

# --------------------------------------------------------------------- forward
def test_forward_dtypes_and_shapes(b0):
    args = _batch([5.0, 10.0, 50.0, 199.0], [0.1, -0.5, 1.3, -2.39], [1, -1, 1, -1])
    out = _run(b0, *args)
    assert set(out) == {"pt_reco", "eta_reco", "phi_reco", "q_reco", "flags"}
    for name in ("pt_reco", "eta_reco", "phi_reco"):
        assert out[name].dtype == torch.float32
        assert out[name].shape == (4,)
    assert out["q_reco"].dtype == torch.int8
    assert out["q_reco"].shape == (4,)
    assert out["flags"].dtype == torch.uint8
    assert out["flags"].shape == (4,)
    assert torch.equal(out["q_reco"], args[0])


def test_residual_is_linear_in_z(b0):
    pt = torch.tensor([4.0, 4.0, 4.0], dtype=torch.float32)
    eta = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32)
    phi = torch.zeros(3, dtype=torch.float32)
    q = torch.ones(3, dtype=torch.int8)
    z = torch.tensor(
        [[0.0, 0.0, 0.0], [2.0, -2.0, 2.0], [-2.0, 2.0, -2.0]], dtype=torch.float32
    )
    out = _run(b0, q, pt, eta, phi, z)
    med_rk = float(b0.med_rk[0])
    sig_rk = float(b0.sigma_rk[0])
    med_eta = float(b0.med_d_eta[0])
    sig_eta = float(b0.sigma_d_eta[0])
    med_phi = float(b0.med_d_phi[0])
    sig_phi = float(b0.sigma_d_phi[0])

    r_k = 4.0 / out["pt_reco"].numpy() - 1.0
    np.testing.assert_allclose(r_k, [med_rk, med_rk + 2 * sig_rk, med_rk - 2 * sig_rk], rtol=1e-6, atol=1e-7)
    d_eta = out["eta_reco"].numpy() - 0.1
    np.testing.assert_allclose(d_eta, [med_eta, med_eta - 2 * sig_eta, med_eta + 2 * sig_eta], atol=1e-6)
    d_phi = np.unwrap(out["phi_reco"].numpy().astype(np.float64))
    np.testing.assert_allclose(d_phi, [med_phi, med_phi + 2 * sig_phi, med_phi - 2 * sig_phi], atol=1e-5)


def test_flags_semantics(b0):
    pt = torch.tensor([3.0, 250.0, 10.0, 10.0], dtype=torch.float32)
    eta = torch.tensor([0.0, 0.0, 2.5, 0.5], dtype=torch.float32)
    q = torch.tensor([1, 1, 1, -1], dtype=torch.int8)
    out = _run(b0, q, pt, eta, torch.zeros(4), torch.zeros(4, 3))
    assert out["flags"].tolist() == [1, 2, 4, 0]


def test_invalid_convention_sets_bit3(b0):
    med = float(b0.med_rk[0])
    sigma = float(b0.sigma_rk[0])
    assert sigma > 0.0
    z0 = (-1.0 - med) / sigma - 1.0
    z = torch.tensor([[z0, 0.0, 0.0]], dtype=torch.float32)
    out = _run(
        b0,
        torch.tensor([1], dtype=torch.int8),
        torch.tensor([4.0], dtype=torch.float32),
        torch.tensor([0.1], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
        z,
    )
    assert out["pt_reco"].item() == 0.0
    assert out["flags"].item() == 8
    assert torch.isfinite(out["eta_reco"]).all()
    assert torch.isfinite(out["phi_reco"]).all()


def test_phi_folding(b0):
    phi = torch.tensor([6.5, -6.5, 3.1], dtype=torch.float32)
    q = torch.ones(3, dtype=torch.int8)
    pt = torch.tensor([4.0, 4.0, 4.0], dtype=torch.float32)
    eta = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32)
    out = _run(b0, q, pt, eta, phi, torch.zeros(3, 3))
    folded = out["phi_reco"].numpy()
    assert np.all(folded > -np.pi) and np.all(folded <= np.pi)
    assert abs(float(folded[0]) - (6.5 - 2.0 * np.pi)) < 1e-3
    assert abs(float(folded[1]) - (-6.5 + 2.0 * np.pi)) < 1e-3


def test_deterministic(b0):
    args = _batch([5.0, 10.0, 50.0], [0.1, -0.5, 1.3], [1, -1, 1], phi=[0.3, -2.0, 3.0])
    first = _run(b0, *args)
    second = _run(b0, *args)
    for name in first:
        assert torch.equal(first[name], second[name])


def test_from_params_json_agrees(b0, params_path):
    other = from_params_json(params_path)
    other.eval()
    args = _batch([5.0, 10.0, 50.0], [0.1, -0.5, 1.3], [1, -1, 1])
    left = _run(b0, *args)
    right = _run(other, *args)
    assert set(left) == set(right)
    for name in left:
        assert torch.equal(left[name], right[name])


def test_metadata(params, b0):
    meta = b0.metadata()
    assert meta["model_id"] == "b0_gauss"
    assert meta["params_version"] == params["params_version"] == "v1"
    assert meta["r_k_variant"] == params["cut"]["name"] == "pass_dxy_eq_1"
    assert meta["dataset"] == params["dataset"]
    assert meta["dataset_manifest_sha256"] == params["dataset_manifest_sha256"]
    assert meta["cut_name"] == "pass_dxy_eq_1"
    assert meta["cut_definition"] == "|dxy| < 0.05 cm"
    assert meta["cut_split"] == "train"
    assert meta["cut_n_used"] == str(params["cut"]["n_used"])
    assert meta["n_cells"] == "288"
    assert meta["n_merges"] == str(params["merge_rule"]["n_merges"])
    grid = json.loads(meta["grid"])
    assert grid["eta_edges"] == params["grid"]["eta_edges"]
    assert grid["pt_edges"] == params["grid"]["pt_edges"]
    assert grid["n_cells"] == params["grid"]["n_cells"]
    assert json.loads(meta["grid_eta_edges"]) == params["grid"]["eta_edges"]
    assert json.loads(meta["cut"])["split"] == "train"


# ------------------------------------------------------------------------- onnx
@pytest.fixture(scope="module")
def b0_onnx(b0, tmp_path_factory):
    from otus_fastsim import export

    out = tmp_path_factory.mktemp("b0onnx") / "b0_gauss_io_v1.onnx"
    result = export.export_model(model=b0, out=out, selfcheck=True)
    return result, out


@pytest.mark.onnx
def test_onnx_parity_and_metadata(b0_onnx, params):
    result, out = b0_onnx
    assert result.opset == 21
    assert result.parity["max"] <= 1e-6
    assert result.metadata["model_id"] == "b0_gauss"
    assert result.metadata["params_version"] == "v1"
    assert result.metadata["r_k_variant"] == "pass_dxy_eq_1"
    assert result.metadata["dataset_manifest_sha256"] == params["dataset_manifest_sha256"]
    grid = json.loads(result.metadata["grid"])
    assert grid["n_cells"] == params["grid"]["n_cells"]
    assert grid["eta_edges"] == params["grid"]["eta_edges"]
    import onnx

    loaded = onnx.load(str(out))
    assert [(item.domain, item.version) for item in loaded.opset_import] == [("", 21)]


@pytest.mark.onnx
def test_onnx_dynamic_batch(b0, b0_onnx):
    import onnxruntime as ort

    result, out = b0_onnx
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for n in (1, 37):
        rng = np.random.default_rng(20261106 + n)
        q = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
        pt = np.exp(rng.uniform(np.log(2.5), np.log(300.0), n)).astype(np.float32)
        eta = rng.uniform(-2.6, 2.6, n).astype(np.float32)
        phi = rng.uniform(-3.2, 3.2, n).astype(np.float32)
        z = rng.standard_normal((n, 3)).astype(np.float32)
        with torch.no_grad():
            ref = b0(
                torch.as_tensor(q),
                torch.as_tensor(pt),
                torch.as_tensor(eta),
                torch.as_tensor(phi),
                torch.as_tensor(z),
            )
        feed = {"q": q, "pt": pt, "eta": eta, "phi": phi, "z": z}
        got = dict(zip([item.name for item in session.get_outputs()], session.run(None, feed)))
        expected_pt = ref["pt_reco"].numpy().astype(np.float64)
        scale = np.maximum(np.abs(expected_pt), 1e-12)
        assert np.max(np.abs(got["pt_reco"].astype(np.float64) - expected_pt) / scale) <= 1e-6
        assert np.allclose(got["eta_reco"], ref["eta_reco"].numpy(), atol=1e-6)
        assert np.allclose(got["phi_reco"], ref["phi_reco"].numpy(), atol=1e-6)
        assert np.array_equal(got["q_reco"], ref["q_reco"].numpy())
        assert np.array_equal(got["flags"], ref["flags"].numpy())
