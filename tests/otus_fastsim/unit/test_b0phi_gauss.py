# -*- coding: utf-8 -*-
"""B0phi baseline: first-harmonic phi modulation of the r_k median, io_v1 semantics, ONNX parity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from otus_fastsim.models.b0_gauss import B0Gauss
from otus_fastsim.models.b0_gauss import load_params as load_b0_params
from otus_fastsim.models.b0phi_gauss import (
    B0phiGauss,
    from_params,
    from_params_json,
    load_params,
)


@pytest.fixture(scope="module")
def params_path(repo_root):
    path = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0phi_params_v1.json"
    if not path.is_file():
        pytest.skip("B0phi parameter table missing (artifacts/b0phi_params_v1.json)")
    return path


@pytest.fixture(scope="module")
def params(params_path):
    return load_params(params_path)


@pytest.fixture(scope="module")
def b0phi(params):
    model = from_params(params)
    model.eval()
    return model


@pytest.fixture(scope="module")
def b0(repo_root):
    path = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0_gauss_params_v1.json"
    if not path.is_file():
        pytest.skip("B0 parameter table missing (artifacts/b0_gauss_params_v1.json)")
    model = B0Gauss.from_params(load_b0_params(path))
    model.eval()
    return model


def _batch(pt, eta, q, phi=None, z=None):
    n = len(pt)
    if phi is None:
        phi = [0.0] * n
    if z is None:
        z = [[0.0, 0.0, 0.0]] * n
    z_tensor = z.to(torch.float32) if isinstance(z, torch.Tensor) else torch.tensor(z, dtype=torch.float32)
    return (
        torch.tensor(q, dtype=torch.int8),
        torch.tensor(pt, dtype=torch.float32),
        torch.tensor(eta, dtype=torch.float32),
        torch.tensor(phi, dtype=torch.float32),
        z_tensor,
    )


def _run(model, *args):
    with torch.no_grad():
        return model(*args)


def _midpoints(record, grid):
    eta_edges = grid["eta_edges"]
    pt_edges = grid["pt_edges"]
    eta_bin = int(record["eta_bin"])
    pt_bin = int(record["pt_bin"])
    eta_mid = 0.5 * (eta_edges[eta_bin] + eta_edges[eta_bin + 1])
    pt_mid = float(np.sqrt(pt_edges[pt_bin] * pt_edges[pt_bin + 1]))
    return pt_mid, eta_mid


# --------------------------------------------------------------------- table
def test_table_shape_and_metadata(params, b0phi):
    grid = params["grid"]
    n_cells = grid["n_cells"]
    assert isinstance(b0phi, B0phiGauss)
    assert b0phi.n_cells == n_cells == 288
    assert b0phi.grid_summary["outside_index"] == n_cells
    assert params["phi_bins"]["n_bins"] == 12
    assert len(params["phi_bins"]["edges"]) == 13
    assert len(params["phi_bins"]["centers"]) == 12
    assert params["phi_fit"]["sigma68_fixed_to_b0"] is True
    assert params["phi_fit"]["d_eta_d_phi_identical_to_b0"] is True
    for name in ("a_rk", "b_rk", "med_rk", "sigma_rk"):
        table = getattr(b0phi, name)
        assert table.shape == (n_cells + 2,)
        assert torch.isfinite(table).all()
    assert float(b0phi.a_rk.abs().max()) < 0.1
    assert float(b0phi.b_rk.abs().max()) < 0.1
    assert len(params["cells"]) == n_cells
    assert len(params["outside"]) == 2


def test_a_b_match_params_json(params, b0phi):
    n_cells = params["grid"]["n_cells"]
    a = b0phi.a_rk.detach().numpy()
    b = b0phi.b_rk.detach().numpy()
    for record in params["cells"]:
        index = int(record["cell"])
        assert np.float32(record["params"]["r_k"]["a"]) == a[index]
        assert np.float32(record["params"]["r_k"]["b"]) == b[index]
    for record in params["outside"]:
        index = n_cells + (0 if int(record["q"]) == 1 else 1)
        assert np.float32(record["params"]["r_k"]["a"]) == a[index]
        assert np.float32(record["params"]["r_k"]["b"]) == b[index]


def test_sigma68_and_d_eta_d_phi_identical_to_b0(params, b0phi, b0):
    assert params["base_table"]["med_sigma_verified_identical"] is True
    for suffix in ("sigma_rk", "sigma_d_eta", "sigma_d_phi", "med_d_eta", "med_d_phi"):
        assert torch.equal(getattr(b0phi, suffix), getattr(b0, suffix)), suffix
    # The frozen r_k median (intercept) is also B0's.
    assert torch.equal(b0phi.med_rk, b0.med_rk)


def test_phi_median_matches_fitted_harmonic(params, b0phi):
    grid = params["grid"]
    centers = params["phi_bins"]["centers"]
    phi = torch.tensor(centers, dtype=torch.float32)
    for record in params["cells"]:
        pt_mid, eta_mid = _midpoints(record, grid)
        index = b0phi.cell_index(
            torch.tensor([pt_mid], dtype=torch.float32),
            torch.tensor([eta_mid], dtype=torch.float32),
            torch.tensor([int(record["q"])], dtype=torch.int8),
        )
        assert int(index.item()) == int(record["cell"])
        got = b0phi.r_k_median(index.expand(phi.shape[0]), phi).detach().numpy()
        rk = record["params"]["r_k"]
        med = np.float32(rk["med"])
        a = np.float32(rk["a"])
        b = np.float32(rk["b"])
        expected = (
            med
            + a * np.cos(np.asarray(centers, dtype=np.float32))
            + b * np.sin(np.asarray(centers, dtype=np.float32))
        )
        assert np.max(np.abs(got - expected)) <= 3e-6, record["cell"]


def test_phi_modulation_amplitude(params, b0phi):
    # r_k(phi=0) - r_k(phi=pi) = 2a and r_k(pi/2) - r_k(-pi/2) = 2b.
    grid = params["grid"]
    amps = [
        (abs(record["params"]["r_k"]["a"]), abs(record["params"]["r_k"]["b"]), record)
        for record in params["cells"]
    ]
    _, _, record = max(amps, key=lambda item: item[0] + item[1])
    a = float(record["params"]["r_k"]["a"])
    b = float(record["params"]["r_k"]["b"])
    pt_mid, eta_mid = _midpoints(record, grid)
    index = b0phi.cell_index(
        torch.tensor([pt_mid], dtype=torch.float32),
        torch.tensor([eta_mid], dtype=torch.float32),
        torch.tensor([int(record["q"])], dtype=torch.int8),
    ).expand(2)
    phi = torch.tensor([0.0, float(np.pi)], dtype=torch.float32)
    got = b0phi.r_k_median(index, phi).detach().numpy()
    assert abs((got[0] - got[1]) - 2.0 * a) <= 5e-6
    phi = torch.tensor([float(np.pi / 2.0), float(-np.pi / 2.0)], dtype=torch.float32)
    got = b0phi.r_k_median(index, phi).detach().numpy()
    assert abs((got[0] - got[1]) - 2.0 * b) <= 5e-6


# ------------------------------------------------------------------- forward
def test_forward_io_v1(b0phi):
    args = _batch([5.0, 10.0, 50.0, 250.0], [0.1, -0.5, 1.3, 2.6], [1, -1, 1, -1], [0.0, 0.7, -2.0, 3.3])
    out = _run(b0phi, *args)
    assert set(out) == {"pt_reco", "eta_reco", "phi_reco", "q_reco", "flags"}
    assert out["pt_reco"].dtype == torch.float32
    assert out["eta_reco"].dtype == torch.float32
    assert out["phi_reco"].dtype == torch.float32
    assert out["q_reco"].dtype == torch.int8
    assert out["flags"].dtype == torch.uint8
    for name in ("pt_reco", "eta_reco", "phi_reco"):
        assert out[name].shape == (4,)
        assert torch.isfinite(out[name]).all()
    assert torch.equal(out["q_reco"], args[0])
    assert torch.all(out["phi_reco"].abs() <= np.pi + 1e-6)


def test_forward_deterministic_and_json_agrees(b0phi, params_path):
    other = from_params_json(params_path)
    other.eval()
    args = _batch([4.0, 9.0, 120.0], [0.3, -1.1, 2.2], [1, 1, -1], [0.4, 2.5, -2.8])
    left = _run(b0phi, *args)
    right = _run(other, *args)
    for name in left:
        assert torch.equal(left[name], right[name]), name


def test_forward_reproduces_probability_properties(b0phi):
    # A Gaussian z0 with sigma68 scaling: the sampled r_k median equals the fitted
    # harmonic and sigma68 matches B0's sigma_rk per cell.
    pt = torch.full((60000,), 6.0, dtype=torch.float32)
    eta = torch.full((60000,), 0.5, dtype=torch.float32)
    q = torch.ones(60000, dtype=torch.int8)
    phi_value = 0.7
    phi = torch.full((60000,), phi_value, dtype=torch.float32)
    generator = torch.Generator().manual_seed(20261106)
    z = torch.zeros(60000, 3)
    z[:, 0] = torch.randn(60000, generator=generator)
    out = _run(b0phi, q, pt, eta, phi, z)
    r_k = (pt / out["pt_reco"] - 1.0).detach().numpy()
    index = int(b0phi.cell_index(pt[:1], eta[:1], q[:1]).item())
    med = float(b0phi.med_rk[index] + b0phi.a_rk[index] * np.cos(phi_value) + b0phi.b_rk[index] * np.sin(phi_value))
    sigma = float(b0phi.sigma_rk[index])
    q16, q50, q84 = np.percentile(r_k, [16, 50, 84])
    assert abs(q50 - med) <= 3e-4
    assert abs(0.5 * (q84 - q16) - sigma) <= 0.01 * sigma


def test_metadata(params, b0phi):
    meta = b0phi.metadata()
    assert meta["model_id"] == "b0phi_gauss"
    assert meta["params_version"] == "v1"
    assert meta["r_k_variant"] == "pass_dxy_eq_1"
    assert meta["cut_name"] == "pass_dxy_eq_1"
    assert meta["cut_split"] == "train"
    assert meta["n_cells"] == "288"
    assert meta["base_table_sha256"] == params["base_table"]["sha256"]
    assert json.loads(meta["phi_bins"])["n_bins"] == 12
    assert json.loads(meta["grid"])["n_cells"] == 288


# ----------------------------------------------------------------------- onnx
@pytest.fixture(scope="module")
def b0phi_onnx(b0phi, tmp_path_factory):
    from otus_fastsim import export

    out = tmp_path_factory.mktemp("b0phionnx") / "b0phi_gauss_io_v1.onnx"
    return export.export_model(model=b0phi, out=out, selfcheck=True), out


@pytest.mark.onnx
def test_onnx_parity_and_metadata(b0phi_onnx, params):
    result, out = b0phi_onnx
    assert result.opset == 21
    assert result.parity["max"] <= 1e-6
    assert result.metadata["model_id"] == "b0phi_gauss"
    assert result.metadata["params_version"] == "v1"
    assert result.metadata["base_table_sha256"] == params["base_table"]["sha256"]
    import onnx

    loaded = onnx.load(str(out))
    assert [(item.domain, item.version) for item in loaded.opset_import] == [("", 21)]


@pytest.mark.onnx
def test_onnx_dynamic_batch(b0phi, b0phi_onnx):
    import onnxruntime as ort

    _result, out = b0phi_onnx
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for n in (1, 37):
        rng = np.random.default_rng(20261106 + n)
        q = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
        pt = np.exp(rng.uniform(np.log(2.5), np.log(300.0), n)).astype(np.float32)
        eta = rng.uniform(-2.6, 2.6, n).astype(np.float32)
        phi = rng.uniform(-3.2, 3.2, n).astype(np.float32)
        z = rng.standard_normal((n, 3)).astype(np.float32)
        with torch.no_grad():
            ref = b0phi(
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
