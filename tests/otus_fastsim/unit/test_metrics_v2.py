# -*- coding: utf-8 -*-
"""Tests for the PREREG_G2 metric layer (metrics v2).

The v1 test suite (tests/unit/test_metrics.py) covers the frozen T6 API.
This file covers the v2 additions:

  * calibration: a "perfect model" (an independent draw from the same truth
    distribution) must give z values compatible with a standard normal under
    the symmetric zero reference, so |z|>3 is rare;
  * sensitivity: an offset, a width change, heavy tails, a phi dependence and
    a three-dimensional correlation must be detected by C3, C1, C2 and C4;
  * the unbiased MMD^2 estimator must average to ~0 on samples from the same
    distribution.

Everything is synthetic and deterministic (fixed seeds), with a small fixed
sample size so the file runs in a few minutes in CI.
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping

import numpy as np
import pytest

from otus_fastsim import metrics as M


GRID = M.GRID_D4
N_PT = GRID.n_pt
RK_SIGMA = 0.017
DETA_SIGMA = 4.0e-3
DPHI_SIGMA = 4.0e-3


# ---------------------------------------------------------------------------
# synthetic events
# ---------------------------------------------------------------------------
def _draw_residuals(
    rng: np.random.Generator,
    phi: np.ndarray,
    *,
    shift: float = 0.0,
    widen: float = 1.0,
    tail_frac: float = 0.0,
    tail_scale: float = 8.0,
    corr: float = 0.0,
    phi_amp: float = 0.0,
    rk_sigma: float = RK_SIGMA,
    deta_sigma: float = DETA_SIGMA,
    dphi_sigma: float = DPHI_SIGMA,
) -> dict[str, np.ndarray]:
    """Residual triplet for the generator kinematics in ``phi``.

    ``corr`` correlates r_k and d_eta while keeping both marginals fixed:
    z1 drives r_k, z2 is independent,
    d_eta = deta_sigma*(corr*z1 + sqrt(1-corr^2)*z2).
    ``phi_amp`` adds a phi-dependent shift to r_k (used for the C2 test).
    ``tail_frac`` adds an independent wide component to r_k (heavy tails).
    """
    n = int(phi.size)
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    r_k = shift + rk_sigma * widen * z1
    if tail_frac > 0.0:
        hit = rng.random(n) < float(tail_frac)
        extra = rng.standard_normal(n) * (float(tail_scale) * rk_sigma)
        r_k = r_k + np.where(hit, extra, 0.0)
    if phi_amp != 0.0:
        r_k = r_k + float(phi_amp) * np.sin(np.asarray(phi, dtype=np.float64))
    d_eta = deta_sigma * (corr * z1 + math.sqrt(max(1.0 - corr * corr, 0.0)) * z2)
    d_phi = dphi_sigma * rng.standard_normal(n)
    return {"r_k": r_k, "d_eta": d_eta, "d_phi": d_phi}


def _kinematics(
    rng: np.random.Generator, n_per_cell: int
) -> dict[str, np.ndarray]:
    """Rows uniform inside every D4 cell, with a charge fixed by the cell."""
    cell_parts: list[np.ndarray] = []
    pt_parts: list[np.ndarray] = []
    eta_parts: list[np.ndarray] = []
    phi_parts: list[np.ndarray] = []
    q_parts: list[np.ndarray] = []
    for cell in range(int(GRID.n_cells)):
        eta_bin = cell // (2 * N_PT)
        pt_bin = (cell // 2) % N_PT
        q = 1 if cell % 2 == 0 else -1
        eta_lo, eta_hi = GRID.eta_edges[eta_bin], GRID.eta_edges[eta_bin + 1]
        pt_lo, pt_hi = GRID.pt_edges[pt_bin], GRID.pt_edges[pt_bin + 1]
        abs_eta = rng.uniform(eta_lo, eta_hi, int(n_per_cell))
        sign = np.where(rng.random(int(n_per_cell)) < 0.5, -1.0, 1.0)
        cell_parts.append(np.full(int(n_per_cell), cell, dtype=np.int64))
        eta_parts.append(sign * abs_eta)
        pt_parts.append(rng.uniform(pt_lo, pt_hi, int(n_per_cell)))
        phi_parts.append(rng.uniform(-math.pi, math.pi, int(n_per_cell)))
        q_parts.append(np.full(int(n_per_cell), q, dtype=np.int8))
    return {
        "cells": np.concatenate(cell_parts),
        "pt": np.concatenate(pt_parts),
        "eta": np.concatenate(eta_parts),
        "phi": np.concatenate(phi_parts),
        "q": np.concatenate(q_parts),
    }


def _events(n_rows: int, rows_per_event: int = 2) -> tuple[np.ndarray, int]:
    """Compact event ids 0..n_events-1, two rows per event."""
    n_events = int(math.ceil(n_rows / float(rows_per_event)))
    events = np.arange(n_rows, dtype=np.int64) // int(rows_per_event)
    return events.astype(np.int64), n_events


def synthetic_dataset(
    *,
    seed: int = 20261106,
    n_per_cell: int = 400,
    rows_per_event: int = 2,
    model_kwargs: Mapping[str, Any] | None = None,
    truth_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Half A / half B truth and an independent model sample on half A.

    Half A and half B are independent draws from the same truth distribution
    (the zero reference), the model shares half A's generator kinematics and
    its own noise draw, exactly like the real harness (model follows event).
    """
    rng = np.random.default_rng(int(seed))
    truth_kwargs = dict(truth_kwargs or {})
    model_kwargs = dict(model_kwargs or {})

    kin_a = _kinematics(rng, int(n_per_cell))
    kin_b = _kinematics(rng, int(n_per_cell))
    truth_a = _draw_residuals(rng, kin_a["phi"], **truth_kwargs)
    truth_b = _draw_residuals(rng, kin_b["phi"], **truth_kwargs)
    model = _draw_residuals(rng, kin_a["phi"], **model_kwargs)

    ev_a, n_ev_a = _events(int(kin_a["cells"].size), int(rows_per_event))
    ev_b, n_ev_b = _events(int(kin_b["cells"].size), int(rows_per_event))
    return {
        "model": model,
        "truth_a": truth_a,
        "truth_b": truth_b,
        "cells_a": kin_a["cells"],
        "cells_b": kin_b["cells"],
        "events_a": ev_a,
        "events_b": ev_b,
        "phi_a": kin_a["phi"],
        "phi_b": kin_b["phi"],
        "n_events_a": int(n_ev_a),
        "n_events_b": int(n_ev_b),
        "kin_a": kin_a,
        "kin_b": kin_b,
    }


def _evaluate(
    data: Mapping[str, Any],
    *,
    components: tuple[str, ...] = ("C1", "C2", "C3", "C4"),
    n_boot: int = 20,
    seed: int = 20261106,
    mmd_max_points: int = 300,
    n_workers: int = 1,
    c4_null_method: str = "permutation",
) -> dict[str, Any]:
    return M.g2_evaluate(
        data["model"],
        data["truth_a"],
        data["truth_b"],
        data["cells_a"],
        data["cells_b"],
        data["events_a"],
        data["events_b"],
        GRID,
        phi_a=data["phi_a"],
        phi_b=data["phi_b"],
        components=components,
        seed=int(seed),
        n_boot=int(n_boot),
        mmd_max_points=int(mmd_max_points),
        n_workers=int(n_workers),
        dataset_tag=424242,
        c4_null_method=str(c4_null_method),
    )


def _z_stats(values: list[float | None], *, require_all: bool = True) -> dict[str, Any]:
    defined = [v for v in values if v is not None]
    if require_all:
        assert len(defined) == len(values), "z values must not be None for the synthetic data"
    arr = np.asarray(defined, dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "n_total": len(values),
            "n_undefined": len(values),
            "mean": None,
            "std": None,
            "median": None,
            "q05": None,
            "q16": None,
            "q84": None,
            "q95": None,
            "min": None,
            "max": None,
            "n_abs_gt_3": 0,
            "n_abs_gt_2": 0,
        }
    return {
        "n": int(arr.size),
        "n_total": len(values),
        "n_undefined": len(values) - int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
        "median": float(np.median(arr)),
        "q05": float(np.percentile(arr, 5.0)),
        "q16": float(np.percentile(arr, 16.0)),
        "q84": float(np.percentile(arr, 84.0)),
        "q95": float(np.percentile(arr, 95.0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n_abs_gt_3": int(np.sum(np.abs(arr) > 3.0)),
        "n_abs_gt_2": int(np.sum(np.abs(arr) > 2.0)),
    }


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------
def test_calibration_core_and_mmd_gives_standard_normal_z() -> None:
    """A perfect model must look like the zero reference (z ~ N(0, 1)).

    Gaussian truth, 400 rows per cell: C1 f3, C3 offset/width and C4 MMD^2 are
    calibrated.  At this sample size the Gaussian f5 is 0 in every cell (the
    expected count is 0.3), hence s0 = 0 and z is undefined; f5 is calibrated
    separately with a larger synthetic sample below.
    """
    data = synthetic_dataset(seed=20261106, n_per_cell=400)
    result = _evaluate(data, components=("C1", "C3", "C4"), n_boot=40, mmd_max_points=400)

    z_c1_f3 = [cell["f3"]["z"] for cell in result["C1"]["cells"]]
    z_c1_f5 = [cell["f5"]["z"] for cell in result["C1"]["cells"]]
    z_c3_off = [cell["offset"]["z"] for cell in result["C3"]["cells"]]
    z_c3_wid = [cell["width_ratio"]["z"] for cell in result["C3"]["cells"]]
    z_c4 = [cell["z"] for cell in result["C4"]["cells"]]

    report = {
        "C1_f3": _z_stats(z_c1_f3, require_all=False),
        "C1_f5_small_sample": _z_stats(z_c1_f5, require_all=False),
        "C3_offset": _z_stats(z_c3_off),
        "C3_width": _z_stats(z_c3_wid),
        "C4_mmd2": _z_stats(z_c4),
    }
    print("CALIBRATION_Z " + json.dumps(report, sort_keys=True))

    # The f5 probability with 400 Gaussian rows per cell is 0.3 expected
    # counts, so nearly every cell has f5 = 0 and an undefined z.  This is the
    # T6 "cell 21 sd = 0" degeneracy and is reported, not hidden.
    assert report["C1_f5_small_sample"]["n_undefined"] >= 30

    assert report["C1_f3"]["n"] >= 38, report["C1_f3"]
    for metric in ("C1_f3", "C3_offset", "C3_width", "C4_mmd2"):
        stats = report[metric]
        assert stats["n"] >= 38, metric
        assert abs(stats["mean"]) < 0.5, (metric, stats)
        assert 0.55 < stats["std"] < 1.8, (metric, stats)
        assert stats["n_abs_gt_3"] <= (5 if metric == "C4_mmd2" else 5), (metric, stats)

    assert result["C1"]["summary"]["n_cells_exceed_f3"] <= 5
    assert result["C3"]["summary"]["n_cells_exceed"] <= 5
    assert result["C4"]["summary"]["n_cells_abs_z_gt_3"] <= 8


def test_calibration_f5_with_heavy_tail_reference() -> None:
    """Calibrate f5 with a 2% wide tail in the truth (f5 ~ 0.8% per cell).

    A pure Gaussian truth has f5 ~ 6e-7: even 8000 rows per cell give ~0 undetected
    tails, so the zero reference has no variance and z is undefined.  A small wide
    component makes f5 measurable while keeping a perfect (same-law) model.
    """
    data = synthetic_dataset(
        seed=20261111,
        n_per_cell=4000,
        truth_kwargs={"tail_frac": 0.02, "tail_scale": 6.0},
        model_kwargs={"tail_frac": 0.02, "tail_scale": 6.0},
    )
    result = _evaluate(data, components=("C1", "C3"), n_boot=40)

    z_f3 = [cell["f3"]["z"] for cell in result["C1"]["cells"]]
    z_f5 = [cell["f5"]["z"] for cell in result["C1"]["cells"]]
    report = {
        "C1_f3_heavy_tail_truth": _z_stats(z_f3, require_all=False),
        "C1_f5_heavy_tail_truth": _z_stats(z_f5, require_all=False),
    }
    print("CALIBRATION_Z_F5 " + json.dumps(report, sort_keys=True))
    stats = report["C1_f5_heavy_tail_truth"]
    assert stats["n"] >= 38, stats
    assert abs(stats["mean"]) < 0.6, stats
    assert 0.5 < stats["std"] < 2.0, stats
    assert stats["n_abs_gt_3"] <= 6, stats


# ---------------------------------------------------------------------------
# sensitivity
# ---------------------------------------------------------------------------
def test_c3_detects_offset_and_width_change() -> None:
    """A shifted and widened model must light up C3 in (almost) every cell."""
    data = synthetic_dataset(
        seed=20261107,
        n_per_cell=400,
        model_kwargs={"shift": 0.6 * RK_SIGMA, "widen": 2.0},
    )
    result = M.g2_tail_core(
        data["model"],
        data["truth_a"],
        data["truth_b"],
        data["cells_a"],
        data["cells_b"],
        data["events_a"],
        data["events_b"],
        GRID,
        seed=20261106,
        n_boot=20,
    )
    assert result["summary"]["n_cells_exceed_c3"] >= 38
    assert result["summary"]["z_offset"]["median"] > 5.0
    assert result["summary"]["z_width"]["median"] > 5.0


def test_c1_detects_heavy_tails() -> None:
    """A 20% wide component raises f3/f5 far beyond the zero reference."""
    data = synthetic_dataset(
        seed=20261108,
        n_per_cell=500,
        truth_kwargs={"tail_frac": 0.02, "tail_scale": 6.0},
        model_kwargs={"tail_frac": 0.2, "tail_scale": 6.0},
    )
    result = M.g2_tail_core(
        data["model"],
        data["truth_a"],
        data["truth_b"],
        data["cells_a"],
        data["cells_b"],
        data["events_a"],
        data["events_b"],
        GRID,
        seed=20261106,
        n_boot=20,
    )
    assert result["summary"]["n_cells_exceed_f3"] >= 30
    assert result["summary"]["n_cells_exceed_f5"] >= 30
    assert result["summary"]["delta_f3"]["median"] > 0.02
    assert result["summary"]["delta_f5"]["median"] > 0.02


def test_c2_detects_phi_dependence() -> None:
    """A phi-modulated r_k median must fail the chi2/ndf <= 2 test in all groups."""
    data = synthetic_dataset(
        seed=20261109,
        n_per_cell=300,
        model_kwargs={"phi_amp": 1.0 * RK_SIGMA},
    )
    result = M.g2_phi_structure(
        data["model"],
        data["truth_a"],
        data["truth_b"],
        data["cells_a"],
        data["cells_b"],
        data["events_a"],
        data["events_b"],
        data["phi_a"],
        data["phi_b"],
        GRID,
        seed=20261106,
        n_boot=20,
    )
    assert result["summary"]["n_groups_pass"] == 0
    chi2 = [g["chi2_per_ndf"] for g in result["groups"]]
    assert min(chi2) > 2.0
    assert float(np.median(chi2)) > 10.0
    assert all(g["n_bins_used"] == 12 for g in result["groups"])


def test_c4_detects_three_dimensional_correlation() -> None:
    """r_k and d_eta correlated while marginals are unchanged: MMD^2 must fire."""
    data = synthetic_dataset(
        seed=20261110,
        n_per_cell=500,
        model_kwargs={"corr": 0.9},
    )
    result = M.g2_mmd_cells(
        data["model"],
        data["truth_a"],
        data["truth_b"],
        data["cells_a"],
        data["cells_b"],
        data["events_a"],
        data["events_b"],
        GRID,
        seed=20261106,
        n_boot=20,
        mmd_max_points=500,
        n_workers=1,
        dataset_tag=424242,
    )
    assert result["summary"]["n_cells_computed"] == int(GRID.n_cells)
    assert result["summary"]["z_median"] > 5.0
    assert result["summary"]["n_cells_abs_z_gt_3"] >= 35


# ---------------------------------------------------------------------------
# unbiased MMD^2
# ---------------------------------------------------------------------------
def test_mmd2_unbiased_mean_is_zero_on_same_distribution() -> None:
    """E[MMD^2_unbiased] = 0 when both samples come from the same law."""
    rng = np.random.default_rng(20261106)
    values: list[float] = []
    for _ in range(60):
        a = rng.standard_normal((150, 3))
        b = rng.standard_normal((150, 3))
        out = M.mmd2_unbiased(a, b, seed=20261106, max_points=1000, block=512)
        values.append(float(out["mmd2"]))
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(arr.size))
    print(
        "UNBIASED_MMD_NULL "
        + json.dumps({"n": int(arr.size), "mean": mean, "se": se,
                      "z_mean": mean / se, "min": float(arr.min()),
                      "max": float(arr.max())}, sort_keys=True)
    )
    assert abs(mean) < 5.0 * se + 1.0e-6
    assert mean < 1.0e-3


def test_mmd2_unbiased_is_deterministic() -> None:
    rng = np.random.default_rng(7)
    a = rng.standard_normal((80, 3))
    b = rng.standard_normal((90, 3))
    first = M.mmd2_unbiased(a, b, seed=20261106, max_points=1000)
    second = M.mmd2_unbiased(a, b, seed=20261106, max_points=1000)
    assert first["mmd2"] == second["mmd2"]
    assert first["bandwidth"] == second["bandwidth"]


def test_half_selection_and_event_identity() -> None:
    """The val split uses event%20 == 1/11 and identities keep collisions visible."""
    events = np.array([1, 11, 21, 31, 41, 51], dtype=np.int64)
    sel = M.half_selection(events)
    np.testing.assert_array_equal(sel["mask_a"], [True, False, True, False, True, False])
    np.testing.assert_array_equal(sel["mask_b"], [False, True, False, True, False, True])
    assert sel["a_value"] == 1 and sel["b_value"] == 11

    ident = M.event_identity(
        np.array([1, 1, 1, 1]),
        np.array([10, 10, 10, 10]),
        np.array([100, 100, 101, 101]),
    )
    assert ident["n_events"] == 2
    assert ident["n_rows"] == 4
    assert ident["n_event_numbers_with_multiple_keys"] == 0
    assert ident["collision_fraction"] == 0.0
