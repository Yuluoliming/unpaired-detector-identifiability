"""Torch checkpoint vs ONNX export parity (release criteria R7.3 and R10).

The delivered models/response_v26.onnx must reproduce the torch forward pass
on random in-domain kinematics.  We compare every exported tensor against the
same quantity computed from the checkpoint through dimuon_anchor.fastsim:
log_w, f_tail, mu, L, core_sigma and off.  The acceptance bound is the
published 1e-5 on the maximum absolute difference over 10^4 random inputs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnxruntime = pytest.importorskip("onnxruntime")

_REPO_ENV = os.environ.get("DIMUON_ANCHOR_REPO")
REPO_ROOT = Path(_REPO_ENV).resolve() if _REPO_ENV else Path(__file__).resolve().parents[1]
CKPT = REPO_ROOT / "models" / "response_v26.pt"
ONNX = REPO_ROOT / "models" / "response_v26.onnx"
META = REPO_ROOT / "models" / "meta.json"

N = 10_000
TOL = 1e-5
SEED = 20261105
OUTPUTS = ("log_w", "f_tail", "mu", "L", "core_sigma", "off")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def _require_inputs():
    if not CKPT.is_file():
        pytest.skip(f"delivered checkpoint not found: {CKPT}")
    if not ONNX.is_file():
        pytest.skip(f"delivered ONNX export not found: {ONNX}")


def _random_inputs():
    rng = np.random.default_rng(SEED)
    pt = rng.uniform(3.5, 40.0, N)
    eta = rng.uniform(-2.4, 2.4, N)
    charge = rng.choice([-1.0, 1.0], N)
    return pt, eta, charge


def _onnx_features(pt, eta, charge):
    return np.stack(
        [np.log(pt) / 5.0, eta, np.abs(eta), charge], axis=1
    ).astype(np.float32)


def _torch_forward(pt, eta, charge):
    from dimuon_anchor.fastsim import FastSimulator

    simulator = FastSimulator(ckpt=str(CKPT))
    model = simulator.model
    log_pt = torch.from_numpy(np.log(pt).astype(np.float32))
    eta_t = torch.from_numpy(eta.astype(np.float32))
    charge_t = torch.from_numpy(charge.astype(np.float32))
    with torch.no_grad():
        hidden = model.condition(log_pt, eta_t, charge_t)
        log_w, mu, cholesky = model.params(log_pt, eta_t, charge_t)
        core = model.core_sigma(log_pt, eta_t, charge_t)
        f_tail = model.f_tail_max * torch.sigmoid(model.head_ftail(hidden))
        off = 0.9 * torch.tanh(model.head_off(hidden))
    return {
        "log_w": log_w.numpy(),
        "f_tail": f_tail.numpy(),
        "mu": mu.numpy(),
        "L": cholesky.numpy(),
        "core_sigma": core.numpy(),
        "off": off.numpy(),
    }


def test_onnx_file_matches_published_metadata():
    _require_inputs()
    if not META.is_file():
        pytest.skip(f"model metadata not found: {META}")
    meta = json.loads(META.read_text(encoding="utf-8"))
    section = meta.get("onnx", {})
    assert section.get("sha256") == _sha256(ONNX)
    assert section.get("bytes") == ONNX.stat().st_size
    if "parity" in section:
        assert section["parity"]["tolerance"] == pytest.approx(TOL)


def test_onnx_graph_interface():
    _require_inputs()
    session = onnxruntime.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    assert len(inputs) == 1
    assert inputs[0].name == "features"
    assert list(inputs[0].shape) == ["n", 4]
    assert [output.name for output in session.get_outputs()] == list(OUTPUTS)


def test_torch_checkpoint_matches_onnx_on_random_inputs():
    _require_inputs()
    pt, eta, charge = _random_inputs()
    torch_out = _torch_forward(pt, eta, charge)

    session = onnxruntime.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    names = [output.name for output in session.get_outputs()]
    arrays = session.run(None, {"features": _onnx_features(pt, eta, charge)})
    onnx_out = dict(zip(names, arrays))

    shapes = {
        "log_w": (N, 2),
        "f_tail": (N, 1),
        "mu": (N, 2, 3),
        "L": (N, 2, 3, 3),
        "core_sigma": (N, 3),
        "off": (N, 3),
    }
    for name in OUTPUTS:
        assert np.asarray(onnx_out[name]).shape == shapes[name]
        actual = np.asarray(onnx_out[name], dtype=np.float64)
        expected = np.asarray(torch_out[name], dtype=np.float64)
        assert actual.shape == expected.shape
        worst = float(np.max(np.abs(actual - expected)))
        assert worst < TOL, f"{name}: max |torch - onnx| = {worst:.3e} >= {TOL:.0e}"

    # the exported mixture weights are a probability vector
    weights = np.exp(np.asarray(onnx_out["log_w"], dtype=np.float64))
    assert np.max(np.abs(weights.sum(axis=1) - 1.0)) < TOL
    # the Cholesky factors are lower triangular with positive diagonal
    cholesky = np.asarray(onnx_out["L"], dtype=np.float64)
    assert np.min(np.diagonal(cholesky, axis1=-2, axis2=-1)) > 0.0
    upper = np.triu_indices(3, k=1)
    assert np.max(np.abs(cholesky[:, :, upper[0], upper[1]])) == 0.0
    # L diagonal equals core_sigma * scale_ladder for the delivered model
    meta = json.loads(META.read_text(encoding="utf-8")) if META.is_file() else None
    if meta is not None:
        ladder = np.asarray(
            meta["model"]["architecture"]["components"][0]["scale_ladder"]
            if isinstance(meta.get("model", {}).get("architecture", {}).get("components"), list)
            else [], dtype=np.float64,
        )
        if ladder.size == 0:
            ladder = np.asarray([1.0, 1.5], dtype=np.float64)
        core = np.asarray(onnx_out["core_sigma"], dtype=np.float64)
        diag = np.diagonal(cholesky, axis1=-2, axis2=-1)  # (N, K, 3)
        expected_diag = core[:, None, :] * ladder[None, :, None]
        assert np.max(np.abs(diag - expected_diag)) < 1e-6
