# -*- coding: utf-8 -*-
"""ONNX export: metadata, dynamic batch and torch/onnxruntime parity."""
from __future__ import annotations

import json

import numpy as np
import pytest

pytestmark = pytest.mark.onnx

INPUT_NAMES = ("q", "pt", "eta", "phi", "z")
OUTPUT_NAMES = ("pt_reco", "eta_reco", "phi_reco", "q_reco", "flags")
EXPECTED_INPUT_TYPES = {"q": "tensor(int8)", "pt": "tensor(float)",
                        "eta": "tensor(float)", "phi": "tensor(float)",
                        "z": "tensor(float)"}
EXPECTED_OUTPUT_TYPES = {"pt_reco": "tensor(float)", "eta_reco": "tensor(float)",
                         "phi_reco": "tensor(float)", "q_reco": "tensor(int8)",
                         "flags": "tensor(uint8)"}


def test_parity_under_tolerance(exported_model):
    from otus_fastsim.export import parity_check
    from otus_fastsim.models.stub_gauss import StubGauss

    diffs = parity_check(StubGauss(), exported_model.path)
    assert diffs["max"] <= 1e-6
    for name in OUTPUT_NAMES:
        assert name in diffs


def test_graph_io_declaration(exported_model):
    import onnxruntime as ort

    session = ort.InferenceSession(str(exported_model.path), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == list(INPUT_NAMES)
    assert [o.name for o in session.get_outputs()] == list(OUTPUT_NAMES)
    assert {i.name: i.type for i in session.get_inputs()} == EXPECTED_INPUT_TYPES
    assert {o.name: o.type for o in session.get_outputs()} == EXPECTED_OUTPUT_TYPES


def test_metadata(exported_model, golden_path):
    from otus_fastsim.export import read_metadata
    from otus_fastsim.paths import sha256_file

    meta = read_metadata(exported_model.path)
    assert meta["schema_version"] == "io_v1"
    assert meta["model_id"] == "stub_gauss"
    assert meta["r_k_variant"] == "pass_dxy_eq_1"
    assert meta["opset"] == str(exported_model.opset)
    assert meta["batch_dim"] == "dynamic (n)"
    assert json.loads(meta["graph_inputs"]) == list(INPUT_NAMES)
    assert meta["golden_values_sha256"] == sha256_file(golden_path)
    assert "r_k <= -1" in meta["invalid_convention"]
    assert meta["golden_values_dataset"].startswith("sim12353_muons_v")
    assert meta["exported_at_utc"]
    assert meta["git_commit"]


def _feed(n: int, seed: int) -> dict[str, np.ndarray]:
    """One deterministic batch of the five graph inputs."""
    rng = np.random.default_rng(seed)
    return {
        "q": rng.choice([-1, 1], size=n).astype(np.int8),
        "pt": np.exp(rng.uniform(np.log(3.5), np.log(120.0), size=n)).astype(np.float32),
        "eta": rng.uniform(-2.3, 2.3, size=n).astype(np.float32),
        "phi": rng.uniform(-np.pi, np.pi, size=n).astype(np.float32),
        "z": rng.standard_normal((n, 3)).astype(np.float32),
    }


def test_dynamic_batch(exported_model):
    import onnxruntime as ort

    session = ort.InferenceSession(str(exported_model.path), providers=["CPUExecutionProvider"])
    for n in (3, 9):
        values = session.run(None, _feed(n, seed=n))
        produced = {name: value for name, value in zip(OUTPUT_NAMES, values)}
        assert produced["pt_reco"].shape == (n,)
        assert produced["flags"].shape == (n,)
        assert produced["pt_reco"].dtype == np.float32
        assert produced["q_reco"].dtype == np.int8
        assert produced["flags"].dtype == np.uint8


def test_opset_import(exported_model):
    import onnx

    model = onnx.load(str(exported_model.path))
    versions = {op.domain: op.version for op in model.opset_import}
    assert versions.get("") == exported_model.opset
