# -*- coding: utf-8 -*-
"""B0e baseline: empirical per-cell quantile response, io_v1 semantics, ONNX parity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from otus_fastsim.models.b0e_empirical import (
    B0eEmpirical,
    from_artifacts,
    load_metadata,
    load_table,
)


@pytest.fixture(scope="module")
def table_path(repo_root):
    path = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0e_quantiles_v1.npz"
    if not path.is_file():
        pytest.skip("B0e quantile table missing (artifacts/b0e_quantiles_v1.npz)")
    return path


@pytest.fixture(scope="module")
def metadata_path(repo_root):
    path = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0e_quantiles_v1.json"
    if not path.is_file():
        pytest.skip("B0e metadata missing (artifacts/b0e_quantiles_v1.json)")
    return path


@pytest.fixture(scope="module")
def table(table_path):
    return load_table(table_path)


@pytest.fixture(scope="module")
def meta(metadata_path):
    return load_metadata(metadata_path)


@pytest.fixture(scope="module")
def b0e(table, meta):
    model = B0eEmpirical(table, meta)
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
    eta_bin = int(record["eta_bin"])
    pt_bin = int(record["pt_bin"])
    eta_edges = grid["eta_edges"]
    pt_edges = grid["pt_edges"]
    eta_mid = 0.5 * (eta_edges[eta_bin] + eta_edges[eta_bin + 1])
    pt_mid = float(np.sqrt(pt_edges[pt_bin] * pt_edges[pt_bin + 1]))
    return pt_mid, eta_mid


def _reference_interp(table_row, u):
    """Linear interpolation of one component's 1,001 quantiles at probabilities u."""
    probs = np.linspace(0.0, 1.0, table_row.shape[0])
    return np.interp(np.asarray(u, dtype=np.float64), probs, table_row.astype(np.float64))


# --------------------------------------------------------------------- table
def test_table_shape_and_metadata(table, table_path, meta, b0e):
    n_cells = meta["grid"]["n_cells"]
    n_q = meta["quantiles"]["n_quantiles"]
    assert n_cells == 288
    assert n_q == 1001
    assert table.shape == (n_cells + 2, 3, n_q)
    assert table.dtype == np.float32
    assert b0e.n_cells == n_cells
    assert b0e.n_quantiles == n_q
    assert b0e.quantiles.shape == (n_cells + 2, 3, n_q)
    assert torch.isfinite(b0e.quantiles).all()
    assert bool((torch.diff(b0e.quantiles, dim=-1) >= 0).all())
    with np.load(table_path) as payload:
        probabilities = np.asarray(payload["probabilities"], dtype=np.float64)
    assert probabilities.shape == (n_q,)
    assert probabilities[0] == 0.0 and probabilities[-1] == 1.0
    assert np.allclose(np.diff(probabilities), 1.0 / 1000.0, atol=1e-15)
    assert "1,001" in json.dumps(meta["quantiles"]) or "1001" in json.dumps(meta["quantiles"])
    for suffix in ("eta_edges", "pt_edges"):
        assert torch.isfinite(getattr(b0e, suffix)).all()
    assert len(meta["cells"]) == n_cells
    assert len(meta["outside"]) == 2


def test_cell_lookup_matches_frozen_formula(meta, b0e):
    grid = meta["grid"]
    for record in meta["cells"][::5]:
        pt_mid, eta_mid = _midpoints(record, grid)
        index = b0e.cell_index(
            torch.tensor([pt_mid], dtype=torch.float32),
            torch.tensor([eta_mid], dtype=torch.float32),
            torch.tensor([int(record["q"])], dtype=torch.int8),
        )
        assert int(index.item()) == int(record["cell"])


def test_merged_cells_share_tables(meta, b0e):
    n_cells = meta["grid"]["n_cells"]
    assert meta["merge_rule"]["n_merges"] == 24
    for group in meta["merge_rule"]["groups"]:
        cells = [int(cell) for cell in group["merged_cells"]]
        assert len(cells) >= 2
        for cell in cells[1:]:
            assert torch.equal(b0e.quantiles[cell], b0e.quantiles[cells[0]]), group


def test_outside_buckets_are_per_charge(meta, b0e):
    n_cells = meta["grid"]["n_cells"]
    for record in meta["outside"]:
        index = n_cells + (0 if int(record["q"]) == 1 else 1)
        assert int(record["n"]) > 0
        assert torch.isfinite(b0e.quantiles[index]).all()
    assert not torch.equal(b0e.quantiles[n_cells], b0e.quantiles[n_cells + 1])


# ------------------------------------------------------------------- sampler
def test_median_is_exact_table_entry(meta, b0e):
    # u = Phi(0) = 0.5 exactly -> x = 500 -> the stored median quantile.
    grid = meta["grid"]
    record = meta["cells"][10]
    pt_mid, eta_mid = _midpoints(record, grid)
    args = _batch([pt_mid] * 4, [eta_mid] * 4, [int(record["q"])] * 4, [0.4] * 4, [[0.0, 0.0, 0.0]] * 4)
    residuals, index = b0e.sample_residuals(*args)
    assert int(index[0].item()) == int(record["cell"])
    expected = b0e.quantiles[int(record["cell"])][:, 500]
    assert torch.equal(residuals[0], expected)


def test_quantile_interpolation_matches_numpy(meta, b0e):
    from scipy.special import ndtri

    grid = meta["grid"]
    record = meta["cells"][42]
    cell = int(record["cell"])
    pt_mid, eta_mid = _midpoints(record, grid)
    probs = np.array([0.001, 0.01, 0.25, 0.5, 0.75, 0.95, 0.999])
    z_values = ndtri(probs)
    z = torch.zeros(len(probs), 3, dtype=torch.float32)
    z[:, 0] = torch.as_tensor(z_values, dtype=torch.float32)
    z[:, 1] = torch.as_tensor(np.ascontiguousarray(z_values[::-1]), dtype=torch.float32)
    z[:, 2] = torch.linspace(-1.0, 1.0, len(probs), dtype=torch.float32)
    args = _batch([pt_mid] * len(probs), [eta_mid] * len(probs), [int(record["q"])] * len(probs), [0.0] * len(probs), z)
    residuals, _index = b0e.sample_residuals(*args)

    # Reference: numpy linear interpolation evaluated at the model's own float32
    # u = Phi(z), which isolates the table lookup + interpolation from the erf
    # implementation.  The tolerance is derived per point: the model rounds the
    # fractional index x = u * 1000 to float32, so |dx| <= eps32 * max(x, 1); one
    # index unit spans |q[i+1] - q[i]|, and the interpolation itself adds
    # O(eps32 * |q|).  The largest r_k spacing is O(1) at the extreme upper tail
    # (the last 1/1000 quantile reaches the maximum residual), which is why a
    # fixed 1e-6 bound only holds away from that last bin.
    with torch.no_grad():
        u_t = (0.5 * (1.0 + torch.erf(z * 0.7071067811865476))).clamp(min=0.0, max=1.0)
    u = u_t.numpy()
    eps32 = float(np.finfo(np.float32).eps)
    for component in range(3):
        row = b0e.quantiles[cell, component].numpy()
        expected = _reference_interp(row, u[:, component])
        got = residuals[:, component].numpy()
        x = u[:, component].astype(np.float32).astype(np.float64) * 1000.0
        i0 = np.clip(np.floor(x).astype(np.int64), 0, row.shape[0] - 2)
        spacing = np.abs(row[i0 + 1].astype(np.float64) - row[i0].astype(np.float64))
        tolerance = eps32 * np.maximum(x, 1.0) * spacing + 4.0 * eps32 * np.abs(expected)
        assert np.all(np.abs(got - expected) <= tolerance), component


def test_standard_normal_noise_reproduces_quantiles(meta, b0e):
    # u = Phi(z), z ~ N(0, 1) => u ~ Uniform(0, 1): empirical quantiles of the
    # sampled component follow the tabulated quantile function.
    grid = meta["grid"]
    record = meta["cells"][3]
    cell = int(record["cell"])
    pt_mid, eta_mid = _midpoints(record, grid)
    n = 200000
    generator = torch.Generator().manual_seed(20261106)
    z = torch.randn(n, 3, generator=generator)
    args = _batch([pt_mid] * n, [eta_mid] * n, [int(record["q"])] * n, [1.1] * n, z)
    residuals, _index = b0e.sample_residuals(*args)
    probs = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    for component in range(3):
        expected = _reference_interp(b0e.quantiles[cell, component].numpy(), probs)
        got = np.quantile(residuals[:, component].numpy(), probs)
        spread = float(np.median(np.abs(expected))) + 1e-6
        assert np.max(np.abs(got - expected)) <= 1e-3 * max(spread, 1e-3) + 5e-4, component
    # Three components are sampled independently.
    corr = np.corrcoef(residuals[:, 0].numpy(), residuals[:, 1].numpy())[0, 1]
    assert abs(float(corr)) < 0.01


# ------------------------------------------------------------------- forward
def test_forward_io_v1(b0e):
    args = _batch([5.0, 10.0, 50.0, 250.0], [0.1, -0.5, 1.3, 2.6], [1, -1, 1, -1], [0.0, 0.7, -2.0, 3.3])
    out = _run(b0e, *args)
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


def test_forward_deterministic(b0e):
    args = _batch([4.0, 9.0, 120.0], [0.3, -1.1, 2.2], [1, 1, -1], [0.4, 2.5, -2.8])
    left = _run(b0e, *args)
    right = _run(b0e, *args)
    for name in left:
        assert torch.equal(left[name], right[name]), name


def test_flags_semantics(b0e):
    args = _batch([3.0, 250.0, 10.0], [0.0, 0.0, 2.5], [1, 1, -1], [0.0, 0.0, 0.0])
    out = _run(b0e, *args)
    assert out["flags"][0].item() & 1 == 1
    assert out["flags"][1].item() & 2 == 2
    assert out["flags"][2].item() & 4 == 4


def test_metadata(meta, b0e):
    metadata = b0e.metadata()
    assert metadata["model_id"] == "b0e_empirical"
    assert metadata["params_version"] == "v1"
    assert metadata["r_k_variant"] == "pass_dxy_eq_1"
    assert metadata["cut_split"] == "train"
    assert metadata["n_cells"] == "288"
    assert metadata["n_quantiles"] == "1001"
    assert metadata["quantile_table_sha256"] == meta["table"]["sha256"]
    assert json.loads(metadata["grid"])["n_cells"] == 288
    assert "Phi" in json.loads(metadata["sampling"])["u_definition"]


# ----------------------------------------------------------------------- onnx
@pytest.fixture(scope="module")
def b0e_onnx(b0e, tmp_path_factory):
    from otus_fastsim import export

    out = tmp_path_factory.mktemp("b0eonnnx") / "b0e_empirical_io_v1.onnx"
    return export.export_model(model=b0e, out=out, selfcheck=True), out


@pytest.mark.onnx
def test_onnx_parity_and_metadata(b0e_onnx, meta):
    result, out = b0e_onnx
    assert result.opset == 21
    assert result.parity["max"] <= 1e-5
    assert result.metadata["model_id"] == "b0e_empirical"
    assert result.metadata["n_quantiles"] == "1001"
    assert result.metadata["quantile_table_sha256"] == meta["table"]["sha256"]
    import onnx

    loaded = onnx.load(str(out))
    assert [(item.domain, item.version) for item in loaded.opset_import] == [("", 21)]


@pytest.mark.onnx
def test_onnx_dynamic_batch(b0e, b0e_onnx):
    import onnxruntime as ort

    _result, out = b0e_onnx
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for n in (1, 37):
        rng = np.random.default_rng(20261106 + n)
        q = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
        pt = np.exp(rng.uniform(np.log(3.5), np.log(200.0), n)).astype(np.float32)
        eta = rng.uniform(-2.4, 2.4, n).astype(np.float32)
        phi = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
        z = rng.standard_normal((n, 3)).astype(np.float32)
        with torch.no_grad():
            ref = b0e(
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
        # The quantile lookup itself agrees; the tail (r_k > 1) amplifies the
        # last-bit difference of torch.erf vs onnxruntime's Erf, so allow 1e-4 there.
        assert np.max(np.abs(got["pt_reco"].astype(np.float64) - expected_pt) / scale) <= 1e-4
        assert np.allclose(got["eta_reco"], ref["eta_reco"].numpy(), atol=1e-5)
        assert np.allclose(got["phi_reco"], ref["phi_reco"].numpy(), atol=1e-5)
        assert np.array_equal(got["q_reco"], ref["q_reco"].numpy())
        assert np.array_equal(got["flags"], ref["flags"].numpy())
