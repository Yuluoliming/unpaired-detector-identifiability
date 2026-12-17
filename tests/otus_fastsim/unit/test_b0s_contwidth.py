# -*- coding: utf-8 -*-
"""B0s: continuous-width lookup model with the phi map; io_v1 semantics, float64 reference, ONNX."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from otus_fastsim.models.b0s_contwidth import (
    ARRAY_NAMES,
    B0sContWidth,
    expected_probabilities,
    load_arrays,
    load_metadata,
)


@pytest.fixture(scope="module")
def arrays_path(repo_root):
    path = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0s_contwidth_v1.npz"
    if not path.is_file():
        pytest.skip("B0s arrays missing (artifacts/b0s_contwidth_v1.npz)")
    return path


@pytest.fixture(scope="module")
def metadata_path(repo_root):
    path = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0s_contwidth_v1.json"
    if not path.is_file():
        pytest.skip("B0s metadata missing (artifacts/b0s_contwidth_v1.json)")
    return path


@pytest.fixture(scope="module")
def arrays(arrays_path):
    return load_arrays(arrays_path)


@pytest.fixture(scope="module")
def meta(metadata_path):
    return load_metadata(metadata_path)


@pytest.fixture(scope="module")
def b0s(arrays, meta):
    model = B0sContWidth(arrays, meta)
    model.eval()
    return model


def _random_batch(n, seed, pt_lo=3.0, pt_hi=260.0, eta_max=2.55):
    rng = np.random.default_rng(seed)
    q = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
    pt = np.exp(rng.uniform(np.log(pt_lo), np.log(pt_hi), n)).astype(np.float32)
    eta = rng.uniform(-eta_max, eta_max, n).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
    z = rng.standard_normal((n, 3)).astype(np.float32)
    return q, pt, eta, phi, z


def _tensors(*values):
    return tuple(torch.as_tensor(v) for v in values)


# ------------------------------------------------------- float64 numpy reference
def _ref_cell(grid, aeta, ptv, q):
    eta_edges = np.asarray(grid["eta_edges"], dtype=np.float64)
    pt_edges = np.asarray(grid["pt_edges"], dtype=np.float64)
    n_pt = int(grid["n_pt_bins"])
    n_cells = int(grid["n_cells"])
    eta_bin = np.searchsorted(eta_edges[1:-1], aeta, side="right")
    pt_bin = np.searchsorted(pt_edges[1:-1], ptv, side="right")
    q_bit = (q != 1).astype(np.int64)
    cell = (eta_bin * n_pt + pt_bin) * 2 + q_bit
    outside = (aeta >= eta_edges[-1]) | (ptv < pt_edges[0]) | (ptv >= pt_edges[-1])
    return np.where(outside, n_cells + q_bit, cell).astype(np.int64)


def _ref_lut(prob, table, row, u):
    idx = np.clip(np.searchsorted(prob, u, side="right") - 1, 0, prob.size - 2)
    return table[row, idx] + (u - prob[idx]) / (prob[idx + 1] - prob[idx]) * (table[row, idx + 1] - table[row, idx])


def _ref_rk(arrays, grid, q, pt, eta, phi, u):
    """r_k in float64 from float32 inputs and a given u (float64); the audit definition."""
    prob = arrays["probabilities"].astype(np.float64)
    t3 = arrays["t3"].astype(np.float64)
    tt = arrays["tt"].astype(np.float64)
    xn = arrays["xn"].astype(np.float64)
    yn = arrays["yn"].astype(np.float64)
    cmap = arrays["cmap"].astype(np.float64)
    n_cells = int(grid["n_cells"])
    per_eta = 2 * int(grid["n_pt_bins"])
    ptv = pt.astype(np.float64)
    etav = eta.astype(np.float64)
    phiv = phi.astype(np.float64)
    cell = _ref_cell(grid, np.abs(etav), ptv, q)
    inside = cell < n_cells
    plain = _ref_lut(prob, t3, cell, u)
    cell_in = np.where(inside, cell, 0)
    eta_bin = cell_in // per_eta
    x = np.log(ptv)
    ln_sigma = np.empty(x.size)
    for k in range(xn.shape[0]):
        sel = eta_bin == k
        if not sel.any():
            continue
        xx = x[sel]
        j = np.clip(np.searchsorted(xn[k], xx, side="right") - 1, 0, xn.shape[1] - 2)
        ln_sigma[sel] = yn[k][j] + (xx - xn[k][j]) * (yn[k][j + 1] - yn[k][j]) / (xn[k][j + 1] - xn[k][j])
    shape = _ref_lut(prob, tt, cell_in, u)
    scaled = inside & (u >= 0.001) & (u <= 0.999)
    r_k = np.where(scaled, t3[cell, 505] + np.exp(ln_sigma) * shape, plain)
    rows, cols = cmap.shape
    row = np.minimum(((etav + 2.4) * (rows / 4.8)).astype(np.int64), rows - 1)
    col = np.minimum(((phiv + np.pi) * (cols / (2.0 * np.pi))).astype(np.int64), cols - 1)
    add = q.astype(np.float64) * (ptv / 45.0) * cmap.ravel()[row * cols + col]
    return r_k + np.where(np.abs(etav) < 2.4, add, 0.0)


# --------------------------------------------------------------------- arrays
def test_arrays_shape_and_metadata(arrays, meta, b0s):
    n_cells = meta["grid"]["n_cells"]
    assert n_cells == 288
    assert set(arrays) == set(ARRAY_NAMES)
    assert arrays["probabilities"].shape == (1011,)
    assert np.array_equal(arrays["probabilities"], expected_probabilities())
    assert arrays["probabilities"][505] == 0.5
    assert arrays["t3"].shape == (n_cells + 2, 1011) and arrays["t3"].dtype == np.float32
    assert arrays["tt"].shape == (n_cells + 2, 1011) and arrays["tt"].dtype == np.float32
    assert arrays["xn"].shape == (12, 12) and arrays["yn"].shape == (12, 12)
    assert arrays["cmap"].shape == (48, 96)
    assert arrays["ang"].shape == (n_cells + 2, 2, 1001) and arrays["ang"].dtype == np.float32
    assert b0s.n_prob == 1011 and b0s.i_med == 505
    assert meta["model_id"] == "b0s_contwidth"
    assert meta["cut"]["split"] == "train"


def test_wrong_probabilities_are_rejected(arrays, meta):
    broken = dict(arrays)
    broken["probabilities"] = np.linspace(0.0, 1.0, 1011)
    with pytest.raises(ValueError):
        B0sContWidth(broken, meta)


def test_table_index_matches_searchsorted(arrays, b0s):
    prob = arrays["probabilities"]
    p32 = prob.astype(np.float32)
    special = np.concatenate([p32, np.nextafter(p32, np.float32(2.0)), np.nextafter(p32, np.float32(-1.0))])
    rng = np.random.default_rng(20261114)
    u = np.concatenate([np.clip(special, 0.0, 1.0), rng.uniform(0.0, 1.0, 200000).astype(np.float32),
                        rng.uniform(0.0, 2e-3, 20000).astype(np.float32),
                        (1.0 - rng.uniform(0.0, 2e-3, 20000)).astype(np.float32)]).astype(np.float64)
    expected = np.clip(np.searchsorted(prob, u, side="right") - 1, 0, prob.size - 2)
    got = b0s.table_index(torch.as_tensor(u)).numpy()
    assert np.array_equal(got, expected)


def test_width_passes_through_the_nodes(arrays, b0s):
    xn = torch.as_tensor(arrays["xn"])
    yn = torch.as_tensor(arrays["yn"])
    for k in range(12):
        eta_bin = torch.full((12,), k, dtype=torch.int64)
        got = b0s.ln_sigma(xn[k], eta_bin)
        assert torch.allclose(got, yn[k], rtol=0.0, atol=1e-12)
    # linear extension beyond the last node
    k = 3
    x = xn[k, -1:] + 0.5
    slope = (yn[k, -1] - yn[k, -2]) / (xn[k, -1] - xn[k, -2])
    got = b0s.ln_sigma(x, torch.tensor([k]))
    assert abs(float(got) - float(yn[k, -1] + 0.5 * slope)) < 1e-12


# -------------------------------------------------------------------- sampler
def test_rk_matches_float64_reference(arrays, meta, b0s):
    q, pt, eta, phi, z = _random_batch(300000, 20261115)
    z[:2000, 0] = np.linspace(-7.0, 7.0, 2000).astype(np.float32)
    pt[2000:2013] = np.asarray(meta["grid"]["pt_edges"], dtype=np.float32)
    eta[2100:2113] = np.asarray(meta["grid"]["eta_edges"], dtype=np.float32)
    tq, tpt, teta, tphi, tz = _tensors(q, pt, eta, phi, z)
    with torch.no_grad():
        u = b0s.uniform(tz)[:, 0]
        got = b0s.rk_from_u(tq, tpt, teta, tphi, u).numpy()
        drawn = b0s.sample_rk(tq, tpt, teta, tphi, tz).numpy()
    expected = _ref_rk(arrays, meta["grid"], q, pt, eta, phi, u.numpy().astype(np.float64))
    assert got.dtype == np.float64
    assert np.max(np.abs(got - expected)) <= 1e-12
    assert np.array_equal(got, drawn)


def test_median_draw_is_median_plus_map(arrays, meta, b0s):
    grid = meta["grid"]
    record = meta["cells"][130]
    eta_edges, pt_edges = grid["eta_edges"], grid["pt_edges"]
    eta_mid = 0.5 * (eta_edges[record["eta_bin"]] + eta_edges[record["eta_bin"] + 1])
    pt_mid = float(np.sqrt(pt_edges[record["pt_bin"]] * pt_edges[record["pt_bin"] + 1]))
    q = np.array([record["q"]], dtype=np.int8)
    pt = np.array([pt_mid], dtype=np.float32)
    eta = np.array([eta_mid], dtype=np.float32)
    phi = np.array([0.3], dtype=np.float32)
    z = np.zeros((1, 3), dtype=np.float32)
    with torch.no_grad():
        got = float(b0s.sample_rk(*_tensors(q, pt, eta, phi, z)))
    cell = int(record["cell"])
    assert int(b0s.cell_index(*_tensors(pt, eta, q))) == cell
    expected = _ref_rk(arrays, grid, q, pt, eta, phi, np.array([0.5]))[0]
    assert abs(got - expected) <= 1e-12
    # tt is the standardised residual: its median is zero up to the float32 storage
    assert abs(float(arrays["tt"][cell, 505])) < 1e-6


def test_map_term(b0s):
    pt = torch.tensor([20.0, 40.0, 40.0, 40.0], dtype=torch.float64)
    eta = torch.tensor([0.33, 0.33, 0.33, 2.45], dtype=torch.float64)
    phi = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    q = torch.tensor([1, 1, -1, 1], dtype=torch.int8)
    add = b0s.map_term(q, pt, eta, phi)
    assert float(add[3]) == 0.0
    assert float(add[1]) == pytest.approx(2.0 * float(add[0]), rel=1e-12)
    assert float(add[2]) == -float(add[1])


def test_angles_identical_to_b0e(repo_root, arrays, b0s):
    table = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0e_quantiles_v2.npz"
    metadata = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0e_quantiles_v2.json"
    if not (table.is_file() and metadata.is_file()):
        pytest.skip("b0e_quantiles_v2 artifacts missing")
    from otus_fastsim.models.b0e_empirical import from_artifacts

    b0e = from_artifacts(table_path=table, metadata_path=metadata).eval()
    assert np.array_equal(arrays["ang"], np.load(table)["quantiles"][:, 1:3, :])
    args = _tensors(*_random_batch(200000, 20261116))
    with torch.no_grad():
        left = b0s(*args)
        right = b0e(*args)
    assert torch.equal(left["eta_reco"], right["eta_reco"])
    assert torch.equal(left["phi_reco"], right["phi_reco"])
    assert torch.equal(left["q_reco"], right["q_reco"])


# -------------------------------------------------------------------- forward
def test_forward_io_v1(b0s):
    q = torch.tensor([1, -1, 1, -1], dtype=torch.int8)
    pt = torch.tensor([5.0, 10.0, 50.0, 250.0], dtype=torch.float32)
    eta = torch.tensor([0.1, -0.5, 1.3, 2.6], dtype=torch.float32)
    phi = torch.tensor([0.0, 0.7, -2.0, 3.1], dtype=torch.float32)
    z = torch.zeros(4, 3, dtype=torch.float32)
    with torch.no_grad():
        out = b0s(q, pt, eta, phi, z)
        again = b0s(q, pt, eta, phi, z)
    assert set(out) == {"pt_reco", "eta_reco", "phi_reco", "q_reco", "flags"}
    assert out["pt_reco"].dtype == torch.float32
    assert out["eta_reco"].dtype == torch.float32
    assert out["phi_reco"].dtype == torch.float32
    assert out["q_reco"].dtype == torch.int8
    assert out["flags"].dtype == torch.uint8
    for name in ("pt_reco", "eta_reco", "phi_reco"):
        assert out[name].shape == (4,)
        assert torch.isfinite(out[name]).all()
        assert torch.equal(out[name], again[name])
    assert torch.equal(out["q_reco"], q)


def test_flags_semantics(b0s):
    q = torch.tensor([1, 1, -1], dtype=torch.int8)
    pt = torch.tensor([3.0, 250.0, 10.0], dtype=torch.float32)
    eta = torch.tensor([0.0, 0.0, 2.5], dtype=torch.float32)
    phi = torch.zeros(3, dtype=torch.float32)
    z = torch.zeros(3, 3, dtype=torch.float32)
    with torch.no_grad():
        out = b0s(q, pt, eta, phi, z)
    assert out["flags"][0].item() & 1 == 1
    assert out["flags"][1].item() & 2 == 2
    assert out["flags"][2].item() & 4 == 4


def test_invalid_residual_is_flagged(arrays, meta):
    synthetic = {name: np.array(value) for name, value in arrays.items()}
    ramp = np.linspace(-2.0, 2.0, 1011, dtype=np.float32)
    synthetic["t3"] = np.tile(ramp, (arrays["t3"].shape[0], 1))
    model = B0sContWidth(synthetic, meta).eval()
    q = torch.tensor([1, 1], dtype=torch.int8)
    pt = torch.tensor([20.0, 20.0], dtype=torch.float32)
    eta = torch.tensor([0.5, 0.5], dtype=torch.float32)
    phi = torch.zeros(2, dtype=torch.float32)
    z = torch.tensor([[-6.0, 0.0, 0.0], [6.0, 0.0, 0.0]], dtype=torch.float32)
    with torch.no_grad():
        out = model(q, pt, eta, phi, z)
    assert out["pt_reco"][0].item() == 0.0
    assert out["flags"][0].item() & 8 == 8
    assert out["pt_reco"][1].item() > 0.0
    assert out["flags"][1].item() & 8 == 0


def test_metadata(meta, b0s):
    metadata = b0s.metadata()
    assert metadata["model_id"] == "b0s_contwidth"
    assert metadata["params_version"] == "v1"
    assert metadata["cut_split"] == "train"
    assert metadata["n_cells"] == "288"
    assert metadata["n_probabilities"] == "1011"
    assert metadata["arrays_sha256"] == meta["table"]["sha256"]
    assert json.loads(metadata["grid"])["n_cells"] == 288


# ----------------------------------------------------------------------- onnx
@pytest.fixture(scope="module")
def b0s_onnx(b0s, tmp_path_factory):
    from otus_fastsim import export

    out = tmp_path_factory.mktemp("b0sonnx") / "b0s_contwidth_io_v1.onnx"
    result = export.export_model(model=b0s, out=out, selfcheck=False)
    # same tolerance as test_b0e_empirical: the fixed 7-row batch, torch against onnxruntime
    parity = export.parity_check(b0s, out, tolerance=1e-5)
    return result, out, parity


@pytest.mark.onnx
def test_onnx_parity_and_metadata(b0s_onnx, meta):
    result, out, parity = b0s_onnx
    assert result.opset == 21
    assert parity["max"] <= 1e-5
    assert result.metadata["model_id"] == "b0s_contwidth"
    assert result.metadata["arrays_sha256"] == meta["table"]["sha256"]
    assert result.size_bytes < 5 * 1024 * 1024
    import onnx

    loaded = onnx.load(str(out))
    assert [(item.domain, item.version) for item in loaded.opset_import] == [("", 21)]


@pytest.mark.onnx
def test_onnx_graph_io_and_dynamic_batch(b0s, b0s_onnx):
    import onnxruntime as ort

    _result, out, _parity = b0s_onnx
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert {i.name: i.type for i in session.get_inputs()} == {
        "q": "tensor(int8)", "pt": "tensor(float)", "eta": "tensor(float)",
        "phi": "tensor(float)", "z": "tensor(float)"}
    assert {o.name: o.type for o in session.get_outputs()} == {
        "pt_reco": "tensor(float)", "eta_reco": "tensor(float)", "phi_reco": "tensor(float)",
        "q_reco": "tensor(int8)", "flags": "tensor(uint8)"}
    for n in (1, 37):
        q, pt, eta, phi, z = _random_batch(n, 20261106 + n, pt_lo=3.5, pt_hi=200.0, eta_max=2.4)
        with torch.no_grad():
            ref = b0s(*_tensors(q, pt, eta, phi, z))
        got = dict(zip([item.name for item in session.get_outputs()],
                       session.run(None, {"q": q, "pt": pt, "eta": eta, "phi": phi, "z": z})))
        expected_pt = ref["pt_reco"].numpy().astype(np.float64)
        scale = np.maximum(np.abs(expected_pt), 1e-12)
        # torch.erf and onnxruntime's Erf differ in the last bit for some inputs; the tails of
        # the quantile function amplify that, so allow 1e-4 as test_b0e_empirical does.
        assert np.max(np.abs(got["pt_reco"].astype(np.float64) - expected_pt) / scale) <= 1e-4
        assert np.allclose(got["eta_reco"], ref["eta_reco"].numpy(), atol=1e-5)
        assert np.allclose(got["phi_reco"], ref["phi_reco"].numpy(), atol=1e-5)
        assert np.array_equal(got["q_reco"], ref["q_reco"].numpy())
        assert np.array_equal(got["flags"], ref["flags"].numpy())
