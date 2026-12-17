# -*- coding: utf-8 -*-
"""Model adapters: batching, dtype casting, torch/onnxruntime agreement."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from otus_fastsim.adapters import (
    OnnxAdapter,
    TorchAdapter,
    from_spec,
    sha256_file,
)

STUB_ONNX = r"D:\otus_program_data\otus_fastsim\artifacts\stub_gauss_io_v1.onnx"


def _gen(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "q": rng.choice([-1, 1], size=n).astype(np.int8),
        "pt": np.exp(rng.uniform(np.log(3.5), np.log(120.0), size=n)),
        "eta": rng.uniform(-2.3, 2.3, size=n),
        "phi": rng.uniform(-np.pi, np.pi, size=n),
    }


def _z(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed + 1).standard_normal((n, 3)).astype(np.float32)


def test_rejects_bad_shapes() -> None:
    adapter = TorchAdapter("toy", _ToyModel())
    with pytest.raises(KeyError):
        adapter.forward({"q": np.zeros(2, dtype=np.int8)}, _z(2, 0))
    with pytest.raises(ValueError):
        adapter.forward(_gen(4, 0), _z(3, 0))
    with pytest.raises(ValueError):
        adapter.forward(_gen(4, 0), _z(4, 0), chunk=0)


def test_empty_batch() -> None:
    adapter = TorchAdapter("toy", _ToyModel())
    out = adapter.forward({key: value[:0] for key, value in _gen(3, 0).items()}, _z(0, 0))
    assert out["pt_reco"].shape == (0,)
    assert out["flags"].dtype == np.uint8


def test_chunking_is_transparent() -> None:
    adapter = TorchAdapter("toy", _ToyModel(), chunk=7)
    gen, z = _gen(20, 1), _z(20, 1)
    once = adapter.forward(gen, z, chunk=1024)
    many = adapter.forward(gen, z, chunk=3)
    for key in ("pt_reco", "eta_reco", "phi_reco"):
        np.testing.assert_allclose(once[key], many[key], rtol=0, atol=0)
    np.testing.assert_array_equal(once["q_reco"], many["q_reco"])
    np.testing.assert_array_equal(once["flags"], many["flags"])


@pytest.mark.onnx
def test_torch_and_onnx_adapters_agree(repo_root: Path) -> None:
    from otus_fastsim.models.stub_gauss import StubGauss

    path = repo_root / STUB_ONNX
    if not path.is_file():
        pytest.skip(f"missing {path}")
    n = 500
    gen, z = _gen(n, 2), _z(n, 2)
    torch_out = TorchAdapter("stub", StubGauss()).forward(gen, z)
    onnx_out = OnnxAdapter("stub", path).forward(gen, z)
    for key in ("pt_reco", "eta_reco", "phi_reco"):
        np.testing.assert_allclose(torch_out[key], onnx_out[key], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(torch_out["q_reco"], onnx_out["q_reco"])
    np.testing.assert_array_equal(torch_out["flags"], onnx_out["flags"])


@pytest.mark.onnx
def test_from_spec_records_provenance(repo_root: Path) -> None:
    path = repo_root / STUB_ONNX
    if not path.is_file():
        pytest.skip(f"missing {path}")
    adapter = from_spec({"name": "stub", "backend": "onnx", "path": STUB_ONNX, "params": [STUB_ONNX]})
    meta = adapter.metadata
    assert meta["backend"] == "onnx"
    assert meta["sha256"] == sha256_file(path)
    assert meta["params"][0]["sha256"] == sha256_file(path)
    assert meta["inputs"] == ["q", "pt", "eta", "phi", "z"]


def test_from_spec_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError):
        from_spec({"name": "x", "backend": "jax"})


class _ToyModel:
    """Deterministic io_v1-shaped stand-in so the tests need no torch module."""

    def __init__(self) -> None:
        import torch

        self._torch = torch

    def eval(self):
        return self

    def to(self, device):
        return self

    def parameters(self):
        return iter(())

    def __call__(self, q, pt, eta, phi, z):
        torch = self._torch
        pt_reco = pt / (1.0 + 0.01 * z[:, 0])
        return {
            "pt_reco": pt_reco,
            "eta_reco": eta + 0.002 * z[:, 1],
            "phi_reco": phi + 0.003 * z[:, 2],
            "q_reco": q,
            "flags": torch.zeros_like(pt, dtype=torch.uint8),
        }
