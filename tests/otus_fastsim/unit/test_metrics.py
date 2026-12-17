"""Unit tests for otus_fastsim.metrics (T6 H2)."""

from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from otus_fastsim import metrics as M

SEED = 20261106


def make_sample(n, rng, *, shift=0.0, scale=1.0, tail_fraction=0.0, tail_size=0.2,
                phi_shift=0.0, base_sigma=0.02):
    """Synthetic truth-like sample with optional controlled distortions."""
    pt = rng.uniform(3.5, 199.0, n)
    eta = rng.uniform(0.0, 2.4, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    charge = rng.choice(np.array([-1, 1], dtype=np.int64), size=n)
    r_k = rng.normal(0.0, base_sigma, n) * scale
    if tail_fraction > 0.0:
        tail = rng.random(n) < tail_fraction
        signs = rng.choice(np.array([-1.0, 1.0]), size=int(tail.sum()))
        r_k[tail] += signs * tail_size
    r_k = r_k + shift
    if phi_shift != 0.0:
        r_k = r_k + phi_shift * (phi > 0.0)
    res = {
        "r_k": r_k,
        "d_eta": rng.normal(0.0, 0.001, n),
        "d_phi": rng.normal(0.0, 0.001, n),
    }
    cells = M.cell_index(pt, eta, charge, M.GRID_D4)
    event_key = np.arange(n, dtype=np.int64) // 2
    return {
        "res": res,
        "cells": cells,
        "phi": phi,
        "eta": eta,
        "pt": pt,
        "event_key": event_key,
    }


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(SEED)
    return make_sample(12000, rng)


@pytest.fixture(scope="module")
def null_model(sample):
    rng = np.random.default_rng(SEED + 1)
    n = sample["cells"].size
    r_k = rng.normal(0.0, 0.02, n)
    res = {
        "r_k": r_k,
        "d_eta": rng.normal(0.0, 0.001, n),
        "d_phi": rng.normal(0.0, 0.001, n),
    }
    return res


@pytest.fixture(scope="module")
def bootstrap(sample):
    return M.bootstrap_perfect_model(
        sample["res"],
        sample["cells"],
        M.GRID_D4,
        n_boot=20,
        seed=SEED,
        event_key=sample["event_key"],
        mmd_max_points=200,
    )


# ---------------------------------------------------------------------------
# Grid and numbering
# ---------------------------------------------------------------------------


def test_grid_definition():
    assert M.GRID_D4.n_eta == 4
    assert M.GRID_D4.n_pt == 5
    assert M.GRID_D4.n_cells == 40
    assert M.GRID_D4.outside_index == 40
    assert M.GRID_FINE.n_eta == 12
    assert M.GRID_FINE.n_pt == 12
    assert M.GRID_FINE.n_cells == 288
    assert M.GRID_FINE.outside_index == 288
    assert M.GRID_D4.cell_labels()[:2] == ["eta0_pt0_qp", "eta0_pt0_qm"]
    assert M.GRID_D4.cell_label(39) == "eta3_pt4_qm"
    assert len(M.GRID_D4.cell_labels()) == 40
    assert M.GRID_FINE.eta_edges[0] == 0.0
    assert M.GRID_FINE.eta_edges[-1] == pytest.approx(2.4)
    assert M.GRID_FINE.pt_edges[0] == pytest.approx(3.5)
    assert M.GRID_FINE.pt_edges[-1] == pytest.approx(200.0)
    desc = M.GRID_D4.describe()
    assert json.dumps(desc)


def test_cell_index_convention():
    # eta 0.3 -> eta_bin 0; pt 10 -> pt_bin 2 (8 <= 10 < 15); q +1 -> q_bit 0.
    assert int(M.cell_index(10.0, 0.3, 1, M.GRID_D4)) == (0 * 5 + 2) * 2
    assert int(M.cell_index(10.0, 0.3, -1, M.GRID_D4)) == (0 * 5 + 2) * 2 + 1
    # eta edge 0.6 goes into bin 1 (searchsorted side="right").
    assert int(M.cell_index(10.0, 0.6, 1, M.GRID_D4)) == (1 * 5 + 2) * 2
    # pt edge 5.0 goes into bin 1.
    assert int(M.cell_index(5.0, 0.3, 1, M.GRID_D4)) == (0 * 5 + 1) * 2
    # out of grid
    assert int(M.cell_index(3.49, 0.3, 1, M.GRID_D4)) == 40
    assert int(M.cell_index(200.0, 0.3, 1, M.GRID_D4)) == 40
    assert int(M.cell_index(10.0, 2.4, 1, M.GRID_D4)) == 40
    assert int(M.cell_index(10.0, 2.5, 1, M.GRID_D4)) == 40
    assert int(M.cell_index(np.nan, 0.3, 1, M.GRID_D4)) == 40
    out = M.cell_index(
        np.array([10.0, 10.0, 10.0]),
        np.array([0.3, 0.3, 2.5]),
        np.array([1, -1, 1]),
        M.GRID_D4,
    )
    assert out.dtype == np.int64
    assert out.tolist() == [4, 5, 40]
    # fine grid covers up to 2.4 only
    assert int(M.cell_index(10.0, 2.39, 1, M.GRID_FINE)) < 288
    assert int(M.cell_index(10.0, 2.41, 1, M.GRID_FINE)) == 288
    assert M.GRID_FINE.cell_label(287) == "eta11_pt11_qm"


# ---------------------------------------------------------------------------
# Residuals and one-sample statistics
# ---------------------------------------------------------------------------


def test_residuals_definitions():
    res = M.residuals(
        gen_pt=np.array([10.0, 0.0]),
        gen_eta=np.array([0.5, 0.5]),
        gen_phi=np.array([3.0, -3.0]),
        reco_pt=np.array([10.0, 2.0]),
        reco_eta=np.array([0.55, 0.5]),
        reco_phi=np.array([-3.1, 3.1]),
    )
    assert res["r_k"][0] == pytest.approx(0.0)
    assert res["r_k"][1] == pytest.approx(-1.0)
    assert res["d_eta"][0] == pytest.approx(0.05)
    assert res["d_phi"][0] == pytest.approx(2.0 * np.pi - 6.1, abs=1e-12)
    assert abs(res["d_phi"][1]) <= np.pi
    assert all(isinstance(v, np.ndarray) for v in res.values())


def test_sample_stats_t3_definitions():
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    stats = M.sample_stats(values)
    q16, q84 = np.percentile(values, [16.0, 84.0])
    q25, q75 = np.percentile(values, [25.0, 75.0])
    med = np.percentile(values, 50.0)
    sigma68 = (q84 - q16) / 2.0
    assert stats["N"] == 6
    assert stats["med"] == pytest.approx(med)
    assert stats["sigma68"] == pytest.approx(sigma68)
    assert stats["sigma_IQR"] == pytest.approx((q75 - q25) / 1.349)
    assert stats["f3"] == pytest.approx(np.mean(np.abs(values - med) > 3.0 * sigma68))
    assert stats["f5"] == pytest.approx(np.mean(np.abs(values - med) > 5.0 * sigma68))
    # single point: sigma68 is zero, tail fractions defined as zero
    single = M.sample_stats(np.array([1.5]))
    assert single["N"] == 1
    assert single["med"] == 1.5
    assert single["sigma68"] == 0.0
    assert single["f3"] == 0.0 and single["f5"] == 0.0
    # empty and all-NaN
    assert M.sample_stats(np.array([]))["N"] == 0
    assert M.sample_stats(np.array([]))["med"] is None
    nan_stats = M.sample_stats(np.array([np.nan, np.inf, -np.inf]))
    assert nan_stats["N"] == 0
    assert nan_stats["sigma68"] is None


# ---------------------------------------------------------------------------
# Per-cell statistics
# ---------------------------------------------------------------------------


def test_cell_stats_structure(sample):
    res = sample["res"]
    cells = sample["cells"]
    values = res["r_k"].copy()
    values[0] = np.nan
    stats = M.cell_stats(values, cells, M.GRID_D4)
    assert len(stats["cells"]) == 40
    assert stats["outside"]["cell"] == 40
    assert stats["outside"]["label"] == "outside"
    assert stats["n_nonfinite_dropped"] == 1
    total = sum(entry["N"] for entry in stats["cells"])
    assert total == stats["n_used"] == values.size - 1
    assert json.dumps(stats)
    for entry in stats["cells"]:
        assert entry["label"] == M.GRID_D4.cell_label(entry["cell"])
        assert entry["q"] in (1, -1)
    # out-of-grid cell IDs fall into the outside bucket
    cells_out = cells.copy()
    cells_out[1] = 40
    stats_out = M.cell_stats(values, cells_out, M.GRID_D4)
    assert stats_out["outside"]["N"] == 1
    assert stats_out["n_used"] == values.size - 2


def test_cell_stats_empty_and_nan():
    stats = M.cell_stats(np.array([]), np.array([]), M.GRID_D4)
    assert stats["n_used"] == 0
    assert stats["outside"]["N"] == 0
    assert len(stats["cells"]) == 40
    all_nan = M.cell_stats(np.full(5, np.nan), np.arange(5), M.GRID_D4)
    assert all_nan["n_used"] == 0
    assert all_nan["n_nonfinite_dropped"] == 5


# ---------------------------------------------------------------------------
# KS and MMD
# ---------------------------------------------------------------------------


def test_ks_1d():
    result = M.ks_1d(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    assert result["statistic"] == pytest.approx(1.0 / 3.0)
    assert result["n_a"] == 3 and result["n_b"] == 3
    assert M.ks_1d(np.array([]), np.array([1.0]))["statistic"] is None
    assert M.ks_1d(np.array([np.nan]), np.array([1.0]))["statistic"] is None


def test_mmd2_basic():
    rng = np.random.default_rng(SEED)
    a = rng.normal(size=(500, 3))
    b = rng.normal(size=(400, 3))
    first = M.mmd2(a, b, seed=SEED, max_points=150)
    second = M.mmd2(a, b, seed=SEED, max_points=150)
    assert first["mmd2"] == second["mmd2"]
    assert first["n_a"] == 150 and first["n_b"] == 150
    assert first["estimator"] == "biased"
    assert first["kernel"] == "gaussian"
    assert first["seed"] == SEED
    assert np.isfinite(first["mmd2"])
    # Same sample: the biased MMD^2 is not exactly zero but small.
    same = M.mmd2(a, a, seed=SEED, max_points=300)
    assert abs(same["mmd2"]) < 0.05
    # Empty / all-NaN inputs must not raise.
    empty = M.mmd2(np.empty((0, 3)), b, seed=SEED)
    assert empty["mmd2"] is None and empty["n_a"] == 0
    nan = M.mmd2(np.full((10, 3), np.nan), b, seed=SEED)
    assert nan["mmd2"] is None
    empty_3d = M.mmd2_3d([], [], seed=SEED)
    assert empty_3d["mmd2"] is None
    with pytest.raises(ValueError):
        M.mmd2_3d(np.zeros((4, 2)), np.zeros((4, 2)), seed=SEED)


# ---------------------------------------------------------------------------
# Comparison and detection power
# ---------------------------------------------------------------------------


def _cells_by_id(entries):
    return {int(entry["cell"]): entry for entry in entries}


def test_null_model_within_two_sigma(sample, null_model, bootstrap):
    cmp = M.compare_cells(
        null_model,
        sample["res"],
        sample["cells"],
        sample["cells"],
        M.GRID_D4,
        seed=SEED,
        mmd_max_points=200,
    )
    boot_cells = _cells_by_id(bootstrap["per_cell"])
    checked = 0
    inside = 0
    for entry in cmp["cells"]:
        cell = int(entry["cell"])
        boot = boot_cells.get(cell)
        if boot is None or entry["N_truth"] < 50 or entry["N_model"] < 50:
            continue
        mean = boot["offset"]["mean"]
        std = boot["offset"]["std"]
        if mean is None or std is None or std <= 0.0:
            continue
        checked += 1
        if abs(entry["offset"] - mean) <= 2.0 * std:
            inside += 1
    assert checked >= 20, checked
    # The fixed-reference bootstrap captures only the resampled side, so the
    # two-sample null is wider than the bootstrap sigma; "most cells" is the
    # acceptance criterion from the task book.
    assert inside / checked >= 0.6, (inside, checked)


def test_detects_offset(sample):
    rng = np.random.default_rng(SEED + 10)
    shifted = make_sample(sample["cells"].size, rng, shift=0.01)
    cmp = M.compare_cells(
        shifted["res"],
        sample["res"],
        sample["cells"],
        sample["cells"],
        M.GRID_D4,
        seed=SEED,
        mmd_max_points=200,
    )
    assert cmp["summary"]["offset"]["median"] > 0.3
    assert cmp["summary"]["offset"]["max"] > 1.0


def test_detects_width(sample):
    rng = np.random.default_rng(SEED + 11)
    wide = make_sample(sample["cells"].size, rng, scale=1.5)
    cmp = M.compare_cells(
        wide["res"],
        sample["res"],
        sample["cells"],
        sample["cells"],
        M.GRID_D4,
        seed=SEED,
        mmd_max_points=200,
    )
    assert cmp["summary"]["width"]["median"] > 1.35
    assert cmp["summary"]["width"]["median"] < 1.75


def test_detects_thick_tails(sample):
    rng = np.random.default_rng(SEED + 12)
    thick = make_sample(sample["cells"].size, rng, tail_fraction=0.06, tail_size=0.2)
    cmp = M.compare_cells(
        thick["res"],
        sample["res"],
        sample["cells"],
        sample["cells"],
        M.GRID_D4,
        seed=SEED,
        mmd_max_points=200,
    )
    assert cmp["summary"]["d_f3"]["median"] > 0.04
    assert cmp["summary"]["d_f5"]["median"] > 0.03


def test_detects_phi_dependence(sample):
    rng = np.random.default_rng(SEED + 13)
    modulated = make_sample(sample["cells"].size, rng, phi_shift=0.02)
    prof = M.profiles(
        modulated["res"]["r_k"],
        modulated["cells"],
        M.GRID_D4,
        phi=modulated["phi"],
        eta_edges=(0.0, 0.6, 1.2, 1.8, 2.4),
        n_phi_bins=12,
    )
    medians = [entry["med"] for entry in prof["phi"] if entry["N"] >= 30]
    assert len(medians) >= 10
    assert max(medians) - min(medians) > 0.015
    # Positive-phi bins are shifted up relative to negative-phi bins.
    pos = [entry["med"] for entry in prof["phi"] if entry["N"] >= 30 and entry["range"][0] >= 0.0]
    neg = [entry["med"] for entry in prof["phi"] if entry["N"] >= 30 and entry["range"][1] <= 0.0]
    assert np.mean(pos) > np.mean(neg) + 0.015


# ---------------------------------------------------------------------------
# Bootstrap, zero reference, profiles, pairs
# ---------------------------------------------------------------------------


def test_bootstrap_structure(sample, bootstrap):
    assert bootstrap["n_boot"] == 20
    assert bootstrap["resampling_unit"] == "event"
    assert bootstrap["n_rows_source"] == sample["cells"].size
    populated = len(np.unique(sample["cells"]))
    assert len(bootstrap["per_cell"]) == populated
    for key in (
        "offset",
        "width",
        "d_f3",
        "d_f5",
        "ks_mean_r_k",
        "ks_mean_d_eta",
        "ks_mean_d_phi",
        "mmd2",
    ):
        metric = bootstrap["per_metric"][key]
        assert len(metric["values"]) == 20
    assert bootstrap["per_metric"]["offset"]["std"] is not None
    assert json.dumps(bootstrap)
    with pytest.raises(ValueError):
        M.bootstrap_perfect_model(
            sample["res"],
            sample["cells"],
            M.GRID_D4,
            n_boot=2,
            seed=SEED,
            event_key=np.zeros(3),
        )


def test_zero_reference(sample):
    mask = np.arange(sample["cells"].size) % 2 == 0
    a = {key: value[mask] for key, value in sample["res"].items()}
    b = {key: value[~mask] for key, value in sample["res"].items()}
    zero = M.zero_reference(
        a,
        b,
        sample["cells"][mask],
        sample["cells"][~mask],
        M.GRID_D4,
        n_boot=3,
        seed=SEED,
        event_key_b=sample["event_key"][~mask],
        mmd_max_points=200,
    )
    assert set(zero["halves"]) == {"a_to_b", "b_to_a"}
    assert "event % 20" in zero["split_rule"]
    assert zero["bootstrap"]["n_boot"] == 3
    assert zero["seeds"]["seed"] == SEED
    assert json.dumps(zero)


def test_profiles_structure(sample):
    prof = M.profiles(
        sample["res"]["r_k"],
        sample["cells"],
        M.GRID_D4,
        phi=sample["phi"],
        eta_edges=(0.0, 0.6, 1.2, 1.8, 2.4),
        n_phi_bins=12,
    )
    assert len(prof["pt"]) == 2 * 5
    assert len(prof["eta"]) == 2 * 4
    assert len(prof["phi"]) == 4 * 2 * 12
    assert all("med" in entry and "sigma68" in entry for entry in prof["pt"])
    assert json.dumps(prof)
    empty = M.profiles(
        np.array([]), np.array([]), M.GRID_D4, phi=np.array([]), eta_edges=(0.0, 2.4)
    )
    assert all(entry["N"] == 0 for entry in empty["pt"])


def test_pair_metrics():
    r_k = np.linspace(-1.0, 1.0, 200)
    pair_i = np.arange(0, 100)
    pair_j = np.arange(100, 200)
    pair = M.pair_metrics(r_k, pair_i, pair_j, seed=SEED, mmd_max_points=100)
    assert pair["n_pairs"] == 100
    assert pair["n_used"] == 100
    assert pair["pearson"] == pytest.approx(np.corrcoef(r_k[:100], r_k[100:])[0, 1])
    assert pair["mmd2"] is None
    with_ref = M.pair_metrics(
        r_k, pair_i, pair_j, seed=SEED, mmd_max_points=100, reference_r_k=r_k
    )
    assert with_ref["mmd2"] is not None
    assert with_ref["mmd2"]["dim"] == 2
    empty = M.pair_metrics(np.array([1.0, 2.0]), [], [], seed=SEED)
    assert empty["n_pairs"] == 0 and empty["pearson"] is None
    assert empty["mmd2"] is None
    bad = np.array([np.nan, 1.0, 2.0])
    partial = M.pair_metrics(bad, np.array([0]), np.array([1]), seed=SEED)
    assert partial["n_pairs"] == 1 and partial["n_used"] == 0


# ---------------------------------------------------------------------------
# Edge cases and import discipline
# ---------------------------------------------------------------------------


def test_empty_inputs_do_not_raise():
    empty_res = {"r_k": np.array([]), "d_eta": np.array([]), "d_phi": np.array([])}
    empty_cells = np.array([], dtype=np.int64)
    assert M.sample_stats(np.array([]))["N"] == 0
    assert M.cell_stats(np.array([]), empty_cells, M.GRID_FINE)["n_used"] == 0
    assert M.ks_1d(np.array([]), np.array([]))["statistic"] is None
    assert M.mmd2(np.array([]), np.array([]), seed=SEED)["mmd2"] is None
    cmp = M.compare_cells(
        empty_res, empty_res, empty_cells, empty_cells, M.GRID_D4,
        seed=SEED, mmd_max_points=50,
    )
    assert cmp["cells"] == []
    assert cmp["summary"]["offset"]["median"] is None
    boot = M.bootstrap_perfect_model(
        empty_res, empty_cells, M.GRID_D4, n_boot=2, seed=SEED, mmd_max_points=50
    )
    assert boot["per_metric"]["offset"]["mean"] is None
    prof = M.profiles(
        np.array([]), empty_cells, M.GRID_D4, phi=np.array([]),
        eta_edges=(0.0, 2.4), n_phi_bins=4,
    )
    assert len(prof["phi"]) == 1 * 2 * 4
    pair = M.pair_metrics(np.array([]), [], [], seed=SEED)
    assert pair["n_pairs"] == 0


def test_single_point_and_nan_inputs():
    one = np.array([0.1])
    one_cell = M.cell_index(np.array([10.0]), np.array([0.3]), np.array([1]), M.GRID_D4)
    stats = M.cell_stats(one, one_cell, M.GRID_D4)
    assert stats["cells"][int(one_cell[0])]["N"] == 1
    cmp = M.compare_cells(
        {"r_k": one, "d_eta": one, "d_phi": one},
        {"r_k": one, "d_eta": one, "d_phi": one},
        one_cell,
        one_cell,
        M.GRID_D4,
        seed=SEED,
        mmd_max_points=10,
    )
    assert len(cmp["cells"]) == 1
    assert cmp["cells"][0]["offset"] is None
    assert cmp["cells"][0]["width"] is None
    nan_res = {"r_k": np.array([np.nan]), "d_eta": np.array([np.nan]), "d_phi": np.array([np.nan])}
    NaN = np.array([np.nan])
    cmp_nan = M.compare_cells(
        nan_res, nan_res, NaN, NaN, M.GRID_D4, seed=SEED, mmd_max_points=10
    )
    assert cmp_nan["cells"] == []
    assert M.profiles(
        NaN, NaN, M.GRID_D4, phi=NaN, eta_edges=(0.0, 2.4)
    )["pt"][0]["N"] == 0


def test_metrics_module_has_no_torch_import():
    source = inspect.getsource(M)
    assert "import torch" not in source
    assert "torch." not in source
