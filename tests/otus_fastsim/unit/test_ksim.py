"""Unit tests for the KSIM flow models (T7b S8)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from otus_fastsim import export, metrics
from otus_fastsim.schema import load_schema
from otus_fastsim.models import ksim

COND_MEAN = [0.0, 0.1, 0.0, 0.0, 0.0]
COND_STD = [1.0, 0.5, 1.0, 1.0, 1.0]
SIGMA68 = [0.02, 0.001, 0.001]


def make_normaliser():
    return ksim.ResidualNormaliser(COND_MEAN, COND_STD, SIGMA68)


def make_inputs(n=128, seed=20261106):
    rng = np.random.default_rng(seed)
    q = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
    pt = np.exp(rng.uniform(np.log(3.5), np.log(200.0), n)).astype(np.float32)
    eta = rng.uniform(-2.4, 2.4, n).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
    z = rng.standard_normal((n, 3)).astype(np.float32)
    return (
        torch.as_tensor(q),
        torch.as_tensor(pt),
        torch.as_tensor(eta),
        torch.as_tensor(phi),
        torch.as_tensor(z),
    )


def small_config(name, width=32, transforms=2, hidden=2, steps=4):
    config = {"family": "cnf", "transforms": transforms, "width": width, "asinh": False}
    if name.startswith("F"):
        config = {"family": "cfm", "hidden": hidden, "width": width, "sampler": "euler", "steps": steps}
    return config


def test_config_table_matches_prereg():
    expected_cnf = {
        "N1": (4, 128, False),
        "N2": (4, 128, True),
        "N3": (4, 256, False),
        "N4": (4, 256, True),
        "N5": (8, 128, False),
        "N6": (8, 128, True),
        "N7": (8, 256, False),
        "N8": (8, 256, True),
    }
    assert set(ksim.CNF_CONFIGS) == set(expected_cnf)
    for name, (transforms, width, asinh) in expected_cnf.items():
        entry = ksim.CNF_CONFIGS[name]
        assert entry["family"] == "cnf"
        assert entry["transforms"] == transforms
        assert entry["width"] == width
        assert entry["asinh"] is asinh
    expected_cfm = {
        "F1": (4, 256, "euler", 32),
        "F2": (4, 256, "midpoint", 16),
        "F3": (4, 512, "euler", 32),
        "F4": (4, 512, "midpoint", 16),
    }
    assert set(ksim.CFM_CONFIGS) == set(expected_cfm)
    for name, (hidden, width, sampler, steps) in expected_cfm.items():
        entry = ksim.CFM_CONFIGS[name]
        assert entry["family"] == "cfm"
        assert entry["hidden"] == hidden
        assert entry["width"] == width
        assert entry["sampler"] == sampler
        assert entry["steps"] == steps
    assert ksim.CFM_SHARED_TRAINING == (("F1", "F2"), ("F3", "F4"))


def test_schema_limits_match_io_v1():
    schema = load_schema()
    assert float(schema.pt_min_gev) == ksim.PT_MIN_GEV
    assert float(schema.pt_max_gev) == ksim.PT_MAX_GEV
    assert float(schema.abs_eta_max) == ksim.ETA_ABS_MAX
    assert ksim.COND_DIM == 5
    assert ksim.Z_DIM == 3


def test_condition_features_guard_and_trigonometry():
    q = torch.tensor([-1, 1], dtype=torch.int8)
    pt = torch.tensor([4.0, 0.0], dtype=torch.float32)
    eta = torch.tensor([0.3, -0.2], dtype=torch.float32)
    phi = torch.tensor([0.5, -1.0], dtype=torch.float32)
    c = ksim.condition_features(q, pt, eta, phi)
    assert c.shape == (2, 5)
    assert float(c[0, 0]) == -1.0
    assert float(c[0, 1]) == pytest.approx(0.25)
    assert float(c[1, 1]) == 0.0
    assert float(c[0, 2]) == pytest.approx(0.3)
    assert float(c[0, 3]) == pytest.approx(math.sin(0.5), rel=1e-6)
    assert float(c[0, 4]) == pytest.approx(math.cos(0.5), rel=1e-6)


def test_fold_phi_matches_metrics_definition():
    # float32 cannot represent odd multiples of pi exactly, so a value that is
    # mathematically exactly on the branch cut may land one ULP either side and
    # the wrapped result may differ from the float64 reference by exactly 2*pi.
    # The physical requirement is the same angle modulo 2*pi inside (-pi, pi].
    values = np.array([-3.0 * math.pi, -math.pi, -math.pi + 1e-6, -0.1, 0.0, 0.1, math.pi, 3.0 * math.pi], dtype=np.float32)
    torch_folded = ksim._fold_phi(torch.as_tensor(values)).numpy()
    numpy_folded = metrics._fold_phi(values.astype(np.float64))
    assert np.all(torch_folded <= math.pi + 1e-6)
    assert np.all(torch_folded > -math.pi - 1e-6)
    angular = np.angle(np.exp(1j * (torch_folded.astype(np.float64) - numpy_folded)))
    np.testing.assert_allclose(angular, 0.0, atol=1e-5)
    # away from the branch cut the two implementations agree to float32 precision
    nearest_cut = np.abs(values.astype(np.float64) - (math.pi + 2.0 * math.pi * np.round((values.astype(np.float64) - math.pi) / (2.0 * math.pi))))
    strict = nearest_cut > 1e-4
    np.testing.assert_allclose(torch_folded[strict], numpy_folded[strict], atol=2e-6)


def test_assemble_outputs_flags_invalid_and_folding():
    q = torch.tensor([-1, 1, 1, 1, 1], dtype=torch.int8)
    pt = torch.tensor([3.0, 5.0, 250.0, 10.0, 10.0], dtype=torch.float32)
    eta = torch.tensor([0.0, 0.0, 0.0, 2.5, 0.0], dtype=torch.float32)
    phi = torch.tensor([0.0, 0.0, 0.0, 0.0, math.pi - 0.01], dtype=torch.float32)
    r = torch.tensor(
        [
            [-2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.02],
        ],
        dtype=torch.float32,
    )
    out = ksim.assemble_outputs(q, pt, eta, phi, r)
    flags = out["flags"]
    assert flags.dtype == torch.uint8
    assert int(flags[0]) == 1 + 8
    assert int(flags[1]) == 0
    assert int(flags[2]) == 2
    assert int(flags[3]) == 4
    assert float(out["pt_reco"][0]) == 0.0
    assert float(out["pt_reco"][1]) == pytest.approx(5.0, rel=1e-6)
    assert out["q_reco"].dtype == torch.int8
    assert torch.equal(out["q_reco"], q)
    assert float(out["phi_reco"][4]) <= math.pi
    assert float(out["phi_reco"][4]) == pytest.approx(-math.pi + 0.01, abs=1e-6)


def test_normaliser_asinh_roundtrip():
    norm = make_normaliser()
    rng = np.random.default_rng(7)
    r = np.stack(
        [
            rng.normal(0.0, 0.02, 1000),
            rng.normal(0.0, 0.001, 1000),
            rng.normal(0.0, 0.001, 1000),
        ],
        axis=-1,
    ).astype(np.float32)
    y = norm.standardise(torch.as_tensor(r))
    y_asinh = torch.cat([torch.asinh(y[:, 0:1]), y[:, 1:]], dim=-1)
    physical = norm.to_physical(y_asinh, asinh=True)
    np.testing.assert_allclose(physical.numpy(), r, atol=1e-6)
    assert float(norm.sigma68[0, 0]) == pytest.approx(SIGMA68[0], rel=1e-7)


def test_cnf_invertibility():
    torch.manual_seed(20261106)
    config = small_config("N1")
    model = ksim.build_model("N1", make_normaliser(), config=config)
    c = torch.randn(64, ksim.COND_DIM)
    z = torch.randn(64, ksim.Z_DIM)
    transform = model.flow.transform(c)
    y = transform.inv(z)
    back = transform(y)
    assert float((back - z).abs().max()) <= 1e-6


def test_cnf_forward_contract():
    torch.manual_seed(20261106)
    q, pt, eta, phi, z = make_inputs(64)
    model = ksim.build_model("N2", make_normaliser(), config={**small_config("N2"), "asinh": True})
    model.eval()
    with torch.no_grad():
        out = model(q, pt, eta, phi, z)
    assert set(out) == {"pt_reco", "eta_reco", "phi_reco", "q_reco", "flags"}
    for name in ("pt_reco", "eta_reco", "phi_reco"):
        assert out[name].shape == (64,)
        assert torch.isfinite(out[name]).all()
    assert out["q_reco"].dtype == torch.int8
    assert out["flags"].dtype == torch.uint8
    folded = out["phi_reco"].numpy()
    assert np.all(folded > -math.pi - 1e-6) and np.all(folded <= math.pi + 1e-6)


def test_cfm_forward_contract_and_determinism():
    torch.manual_seed(20261106)
    q, pt, eta, phi, z = make_inputs(64)
    model = ksim.build_model("F1", make_normaliser(), config=small_config("F1"))
    model.eval()
    with torch.no_grad():
        first = model(q, pt, eta, phi, z)
        second = model(q, pt, eta, phi, z)
    for name in first:
        assert torch.equal(first[name], second[name])
    assert first["pt_reco"].shape == (64,)
    assert first["flags"].dtype == torch.uint8


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(20261106)
    q, pt, eta, phi, z = make_inputs(32)
    model = ksim.build_model("N1", make_normaliser(), config=small_config("N1"))
    model.eval()
    path = tmp_path / "model.pt"
    ksim.save_checkpoint(path, model, training={"epoch": 3, "val_loss": 1.25})
    loaded = ksim.KsimCNF.from_checkpoint(path)
    assert loaded.config_name == "N1"
    with torch.no_grad():
        expected = model(q, pt, eta, phi, z)
        actual = loaded(q, pt, eta, phi, z)
    for name in expected:
        assert torch.equal(expected[name], actual[name])
    payload = ksim.load_checkpoint(path)
    assert payload["schema"] == ksim.CHECKPOINT_SCHEMA
    assert payload["training"]["epoch"] == 3
    assert payload["normalisation"]["sigma68"] == pytest.approx(SIGMA68)


@pytest.mark.onnx
def test_export_parity_within_1e_4(tmp_path):
    import onnxruntime as ort

    torch.manual_seed(20261106)
    q, pt, eta, phi, z = make_inputs(256)
    model = ksim.build_model("N1", make_normaliser(), config=small_config("N1"))
    model.eval()
    target = tmp_path / "ksim_test.onnx"
    result = export.export_model(model=model, out=target, selfcheck=False)
    assert result.size_bytes > 0
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    feed = {
        "q": q.numpy(),
        "pt": pt.numpy(),
        "eta": eta.numpy(),
        "phi": phi.numpy(),
        "z": z.numpy(),
    }
    values = session.run(None, feed)
    produced = {item.name: value for item, value in zip(session.get_outputs(), values)}
    with torch.no_grad():
        reference = model(q, pt, eta, phi, z)
    for name in ("eta_reco", "phi_reco"):
        diff = np.max(np.abs(produced[name] - reference[name].numpy()))
        assert diff <= 1e-4, (name, diff)
    expected_pt = reference["pt_reco"].numpy().astype(np.float64)
    actual_pt = produced["pt_reco"].astype(np.float64)
    scale = np.maximum(np.abs(expected_pt), 1e-12)
    assert np.max(np.abs(actual_pt - expected_pt) / scale) <= 1e-4
    assert np.array_equal(produced["q_reco"], reference["q_reco"].numpy())
    assert np.array_equal(produced["flags"], reference["flags"].numpy())
    metadata = export.read_metadata(target)
    assert metadata["model_id"] == "ksim_cnf"
    assert json.loads(metadata["ksim_config"])["family"] == "cnf"
