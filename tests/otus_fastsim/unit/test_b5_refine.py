# -*- coding: utf-8 -*-
"""B5 baseline: B0e sampler plus a three-component MLP correction, io_v1 semantics, ONNX parity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from otus_fastsim.models.b0e_empirical import B0eEmpirical
from otus_fastsim.models.b5_refine import (
    B5Refine,
    CONDITION_COMPONENTS,
    MLP_CONFIG,
    from_artifacts,
    make_mlp,
)


@pytest.fixture(scope="module")
def weights_path(repo_root):
    path = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b5_refine_v1.pt"
    if not path.is_file():
        pytest.skip("B5 weights missing (artifacts/b5_refine_v1.pt)")
    return path


@pytest.fixture(scope="module")
def table_path(repo_root):
    path = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0e_quantiles_v1.npz"
    if not path.is_file():
        pytest.skip("B0e quantile table missing")
    return path


@pytest.fixture(scope="module")
def metadata_path(repo_root):
    path = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0e_quantiles_v1.json"
    if not path.is_file():
        pytest.skip("B0e metadata missing")
    return path


@pytest.fixture(scope="module")
def base(table_path, metadata_path):
    model = B0eEmpirical.from_artifacts(table_path, metadata_path)
    model.eval()
    return model


@pytest.fixture(scope="module")
def b5(weights_path, table_path, metadata_path):
    model = from_artifacts(weights_path, table_path, metadata_path)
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


# ---------------------------------------------------------------------- model
def test_mlp_configuration(b5):
    n_parameters = sum(p.numel() for p in b5.mlp.parameters())
    assert n_parameters == 34563
    assert MLP_CONFIG == {
        "input_dim": 8,
        "hidden_dim": 128,
        "n_hidden": 3,
        "activation": "SiLU",
        "output_dim": 3,
    }
    modules = [module for module in b5.mlp if isinstance(module, torch.nn.Linear)]
    assert len(modules) == 4
    assert [module.out_features for module in modules] == [128, 128, 128, 3]
    assert any(isinstance(module, torch.nn.SiLU) for module in b5.mlp)


def test_zero_initialisation_reproduces_b0e(base, b5):
    zero = B5Refine(base, b5.condition_mean, b5.condition_std, mlp=make_mlp())
    zero.eval()
    args = _batch([5.0, 10.0, 50.0, 250.0], [0.1, -0.5, 1.3, 2.6], [1, -1, 1, -1], [0.0, 0.7, -2.0, 3.3], [[0.2, -0.4, 1.1]] * 4)
    ref = _run(base, *args)
    got = _run(zero, *args)
    for name in ref:
        assert torch.equal(got[name], ref[name]), name


def test_delta_r_shape_and_condition(b5):
    args = _batch([5.0, 10.0], [0.2, -0.9], [1, -1], [0.3, -1.4])
    q, pt, eta, phi, z = args
    residuals, index = b5.base.sample_residuals(*args)
    condition = b5.condition(q, pt, eta, phi)
    assert condition.shape == (2, 5)
    assert list(CONDITION_COMPONENTS) == ["q", "inv_pt", "eta", "sin_phi", "cos_phi"]
    raw = torch.stack(
        [
            q.to(torch.float32),
            1.0 / pt,
            eta,
            torch.sin(phi),
            torch.cos(phi),
        ],
        dim=1,
    )
    expected = (raw - b5.condition_mean) / b5.condition_std
    assert torch.allclose(condition, expected, atol=1e-6)
    delta = b5.delta_r(residuals, condition)
    assert delta.shape == (2, 3)
    assert torch.isfinite(delta).all()
    assert torch.equal(delta, b5.mlp(torch.cat([residuals, condition], dim=1)))


def test_forward_io_v1(b5):
    args = _batch([5.0, 10.0, 50.0, 250.0], [0.1, -0.5, 1.3, 2.6], [1, -1, 1, -1], [0.0, 0.7, -2.0, 3.3])
    out = _run(b5, *args)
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


def test_forward_deterministic(b5):
    args = _batch([4.0, 9.0, 120.0], [0.3, -1.1, 2.2], [1, 1, -1], [0.4, 2.5, -2.8])
    left = _run(b5, *args)
    right = _run(b5, *args)
    for name in left:
        assert torch.equal(left[name], right[name]), name


def test_checkpoint_and_metadata(b5, weights_path):
    payload = torch.load(weights_path, map_location="cpu", weights_only=False)
    assert payload["model_id"] == "b5_refine"
    assert payload["format"] == "b5_refine_v1"
    assert payload["seed"] == 20261106
    assert payload["mlp_config"]["output_dim"] == 3
    assert set(payload["mlp_state_dict"]) == set(b5.mlp.state_dict())
    train_info = payload["train_info"]
    for key in ("epochs_run", "best_epoch", "best_val_mmd", "train_rows", "gpu"):
        assert key in train_info
    meta = b5.metadata()
    assert meta["model_id"] == "b5_refine"
    assert meta["params_version"] == "v1"
    assert meta["output_dim"] == "3"
    assert "three components" in meta["dr_definition"]
    assert meta["mlp_parameter_count"] == "34563"
    assert json.loads(meta["condition_components"]) == list(CONDITION_COMPONENTS)
    assert meta["b0e_table_sha256"] == b5.b0e_table_sha256


# ----------------------------------------------------------------------- onnx
@pytest.fixture(scope="module")
def b5_onnx(b5, tmp_path_factory):
    from otus_fastsim import export

    out = tmp_path_factory.mktemp("b5onnx") / "b5_refine_io_v1.onnx"
    return export.export_model(model=b5, out=out, selfcheck=True), out


@pytest.mark.onnx
def test_onnx_parity_and_metadata(b5_onnx):
    result, out = b5_onnx
    assert result.opset == 21
    # B5 contains the B0e quantile sampler (torch.erf); the tail amplifies the
    # last-bit erf difference, so the bound is looser than for the Gaussian models.
    assert result.parity["max"] <= 1e-4
    assert result.metadata["model_id"] == "b5_refine"
    assert result.metadata["output_dim"] == "3"
    assert "three components" in result.metadata["dr_definition"]
    import onnx

    loaded = onnx.load(str(out))
    assert [(item.domain, item.version) for item in loaded.opset_import] == [("", 21)]


@pytest.mark.onnx
def test_onnx_runs_with_dynamic_batch(b5, b5_onnx):
    import onnxruntime as ort

    _result, out = b5_onnx
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for n in (1, 11):
        rng = np.random.default_rng(20261106 + n)
        q = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
        pt = np.exp(rng.uniform(np.log(3.5), np.log(200.0), n)).astype(np.float32)
        eta = rng.uniform(-2.4, 2.4, n).astype(np.float32)
        phi = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
        z = rng.standard_normal((n, 3)).astype(np.float32)
        with torch.no_grad():
            ref = b5(
                torch.as_tensor(q),
                torch.as_tensor(pt),
                torch.as_tensor(eta),
                torch.as_tensor(phi),
                torch.as_tensor(z),
            )
        feed = {"q": q, "pt": pt, "eta": eta, "phi": phi, "z": z}
        got = dict(zip([item.name for item in session.get_outputs()], session.run(None, feed)))
        assert np.array_equal(got["q_reco"], ref["q_reco"].numpy())
        assert np.array_equal(got["flags"], ref["flags"].numpy())
        assert np.allclose(got["eta_reco"], ref["eta_reco"].numpy(), atol=1e-5)
        assert np.allclose(got["phi_reco"], ref["phi_reco"].numpy(), atol=1e-5)
        expected_pt = ref["pt_reco"].numpy().astype(np.float64)
        scale = np.maximum(np.abs(expected_pt), 1e-12)
        assert np.max(np.abs(got["pt_reco"].astype(np.float64) - expected_pt) / scale) <= 1e-4


@pytest.mark.onnx
def test_shipped_onnx_metadata(repo_root):
    path = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b5_refine_io_v1.onnx"
    if not path.is_file():
        pytest.skip("B5 ONNX artifact missing (artifacts/b5_refine_io_v1.onnx)")
    from otus_fastsim import export

    meta = export.read_metadata(path)
    assert meta["model_id"] == "b5_refine"
    assert meta["output_dim"] == "3"
    assert "three components" in meta["dr_definition"]
    assert meta["mlp_parameter_count"] == "34563"
