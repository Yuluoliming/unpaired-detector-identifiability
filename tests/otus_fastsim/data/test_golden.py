# -*- coding: utf-8 -*-
"""Re-derive the golden values from the derived dataset (marked: data).

The golden file was produced by code/t4_e3.py with code/t3_common.py.  It carries
two r_k variants computed on the train split: cut A (pass_dxy_all, every row) and
cut B (pass_dxy_eq_1, rows with pass_dxy == 1, i.e. |Muon_dxy| < 0.05 cm).  Cut B
is the T6 default, cut A stays available for comparison.

* split rule: event % 10 == 0 -> test, == 1 -> val, else train (column "split");
* r_k = gen_pt / reco_pt - 1, train split only, non-finite rows dropped;
* cell = eta_bin * 5 + pt_bin from gen-level pT and |eta| (edges below), -1 outside;
* med / sigma68 / sigma_IQR / f3 / f5 as defined in code/t3_common.py:stats.

The tolerance is a relative 1e-6 on the statistics; row and cell counts must match
exactly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from otus_fastsim import paths
from otus_fastsim.models.stub_gauss import rk_cells

pytestmark = pytest.mark.data

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
N_ETA = len(ETA_EDGES) - 1
N_PT = len(PT_EDGES) - 1
SPLIT_CODES = {"train": 0, "val": 1, "test": 2}
RTOL = 1e-6
SAMPLE_ALL = "pass_dxy_all"
SAMPLE_CUT_B = "pass_dxy_eq_1"
SAMPLES = (SAMPLE_ALL, SAMPLE_CUT_B)
COUNT_FIELDS = {SAMPLE_ALL: "n_rows", SAMPLE_CUT_B: "n_rows_pass_dxy"}


def _stats(values: np.ndarray) -> dict:
    """med, sigma68, sigma_IQR, f3 and f5 of one sample (mirrors t3_common.stats)."""
    v = np.asarray(values, dtype=np.float64)
    q16, q50, q84 = np.percentile(v, [16.0, 50.0, 84.0])
    s68 = 0.5 * (float(q84) - float(q16))
    q25, q75 = np.percentile(v, [25.0, 75.0])
    siqr = (float(q75) - float(q25)) / 1.349
    if s68 > 0.0:
        f3 = float(np.mean(np.abs(v - q50) > 3.0 * s68))
        f5 = float(np.mean(np.abs(v - q50) > 5.0 * s68))
    else:
        f3 = f5 = 0.0
    return {
        "N": int(v.size),
        "med": float(q50),
        "sigma68": s68,
        "sigma_IQR": siqr,
        "f3": f3,
        "f5": f5,
    }


def _cell_of(pt: np.ndarray, eta: np.ndarray) -> np.ndarray:
    ie = np.searchsorted(ETA_EDGES, np.abs(eta), side="right") - 1
    ip = np.searchsorted(PT_EDGES, pt, side="right") - 1
    ok = (ie >= 0) & (ie < N_ETA) & (ip >= 0) & (ip < N_PT)
    return np.where(ok, ie * N_PT + ip, -1).astype(np.int16)


def _r_k(gen_pt: np.ndarray, reco_pt: np.ndarray) -> np.ndarray:
    out = np.full(gen_pt.shape, np.nan, dtype=np.float64)
    return np.divide(gen_pt, reco_pt, out=out, where=reco_pt != 0) - 1.0


@pytest.fixture(scope="module")
def dataset_dir(golden: dict):
    name = golden["dataset"]
    try:
        root = paths.datasets_root()
    except paths.PathConfigError as exc:
        pytest.skip(f"datasets root is not configured: {exc}")
    directory = root / name
    if not (directory / "manifest.json").is_file():
        pytest.skip(f"derived dataset not present: {directory}")
    return directory


@pytest.fixture(scope="module", params=SAMPLES, ids=SAMPLES)
def sample_key(request) -> str:
    return request.param


@pytest.fixture(scope="module")
def recomputed(golden: dict, dataset_dir, sample_key: str) -> dict:
    """Stream the shards once, keeping row counts and train-split statistics.

    For cut B the split counts are taken over pass_dxy == 1 rows and the statistics
    over train & pass_dxy == 1, so the same code path serves both golden variants.
    """
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    cut_b = sample_key == SAMPLE_CUT_B
    counts = np.zeros(len(SPLIT_CODES), dtype=np.int64)
    rk_parts: list[np.ndarray] = []
    cell_parts: list[np.ndarray] = []
    for shard in manifest["shards"]:
        with np.load(dataset_dir / shard["file"]) as data:
            gen_pt = np.asarray(data["gen_pt"], dtype=np.float64)
            gen_eta = np.asarray(data["gen_eta"], dtype=np.float64)
            reco_pt = np.asarray(data["reco_pt"], dtype=np.float64)
            split = np.asarray(data["split"])
            pass_dxy = np.asarray(data["pass_dxy"], dtype=np.uint8)
        if gen_pt.shape != reco_pt.shape or gen_pt.shape != split.shape:
            raise AssertionError(f"shard {shard['file']}: column lengths differ")
        if pass_dxy.shape != split.shape:
            raise AssertionError(f"shard {shard['file']}: pass_dxy length differs")
        selected = (pass_dxy == 1) if cut_b else np.ones(split.shape, dtype=bool)
        counts += np.bincount(split[selected].astype(np.int64), minlength=len(SPLIT_CODES))[
            : len(SPLIT_CODES)
        ]
        train = selected & (split == SPLIT_CODES["train"])
        rk_parts.append(_r_k(gen_pt[train], reco_pt[train]))
        cell_parts.append(_cell_of(gen_pt[train], gen_eta[train]))

    rk = np.concatenate(rk_parts) if rk_parts else np.empty(0, dtype=np.float64)
    cell = np.concatenate(cell_parts) if cell_parts else np.empty(0, dtype=np.int16)
    finite = np.isfinite(rk)
    rk_ok = rk[finite]
    cell_ok = cell[finite]

    cells = {}
    for i in range(N_ETA):
        for j in range(N_PT):
            index = i * N_PT + j
            cells[index] = _stats(rk_ok[cell_ok == index])
    return {
        "sample_key": sample_key,
        "counts": counts,
        "all": _stats(rk_ok),
        "cells": cells,
        "outside": _stats(rk_ok[cell_ok < 0]),
        "n_nonfinite": int((~finite).sum()),
        "n_rows_total": int(counts.sum()),
    }


def test_split_row_counts_exact(golden: dict, recomputed: dict, sample_key: str):
    expected = golden[COUNT_FIELDS[sample_key]]
    for split, code in SPLIT_CODES.items():
        assert int(recomputed["counts"][code]) == int(expected[split]), split
    assert recomputed["n_rows_total"] == int(expected["total"])


def test_train_all_statistics(golden: dict, recomputed: dict, sample_key: str):
    _cells, reference = rk_cells(golden, sample_key=sample_key)
    stats = reference["all"]
    mine = recomputed["all"]
    assert mine["N"] == int(stats["N"])
    for field in ("med", "sigma68", "sigma_IQR", "f3", "f5"):
        assert mine[field] == pytest.approx(float(stats[field]), rel=RTOL, abs=0.0), field
    assert int(reference["n_used"]) == int(stats["N"])
    expected_dropped = golden["r_k"]["samples"][sample_key].get("n_nonfinite_dropped")
    if expected_dropped is not None:
        assert recomputed["n_nonfinite"] == int(expected_dropped)


@pytest.mark.parametrize("index", [*range(N_ETA * N_PT)])
def test_cell_statistics(golden: dict, recomputed: dict, sample_key: str, index: int):
    cells, _reference = rk_cells(golden, sample_key=sample_key)
    reference = {int(c["cell"]): c for c in cells}[index]
    mine = recomputed["cells"][index]
    assert mine["N"] == int(reference["N"]), index
    for field in ("med", "sigma68", "sigma_IQR", "f3", "f5"):
        assert mine[field] == pytest.approx(float(reference[field]), rel=RTOL, abs=0.0), field


def test_cell_counts_add_up(recomputed: dict):
    total = sum(cell["N"] for cell in recomputed["cells"].values()) + recomputed["outside"]["N"]
    assert total == recomputed["all"]["N"]


def test_outside_grid_statistics(golden: dict, recomputed: dict, sample_key: str):
    _cells, reference = rk_cells(golden, sample_key=sample_key)
    stats = reference["outside"]
    mine = recomputed["outside"]
    assert mine["N"] == int(stats["N"])
    for field in ("med", "sigma68", "sigma_IQR", "f3", "f5"):
        assert mine[field] == pytest.approx(float(stats[field]), rel=RTOL, abs=0.0), field

# ---------------------------------------------------------------------------
# T7b S1: golden values for the prime calibers A' and B'
# (PREREG_G2 v1.1 section 2; PLAN_v1.5 D33)
# ---------------------------------------------------------------------------
GOLDEN_CALIBERS_FILENAME = "golden_values_Bprime_Aprime.json"
CALIBER_SAMPLES = ("Aprime", "Bprime")


@pytest.fixture(scope="session")
def golden_calibers(repo_root: Path) -> dict:
    path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\tests\otus_fastsim") / "golden" / GOLDEN_CALIBERS_FILENAME
    if not path.is_file():
        pytest.skip("caliber golden values missing: " + str(path))
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def calibers_dataset_dir(golden_calibers: dict) -> Path:
    name = golden_calibers["dataset"]
    try:
        root = paths.datasets_root()
    except paths.PathConfigError as exc:
        pytest.skip(f"datasets root is not configured: {exc}")
    directory = root / name
    if not (directory / "manifest.json").is_file():
        pytest.skip(f"derived dataset not present: {directory}")
    return directory


@pytest.fixture(scope="module", params=CALIBER_SAMPLES, ids=CALIBER_SAMPLES)
def recomputed_caliber(request, golden_calibers: dict, calibers_dataset_dir) -> dict:
    """Stream the shards once per caliber: split counts and train r_k statistics."""
    from otus_fastsim import caliber

    cid = request.param
    manifest = json.loads(
        (calibers_dataset_dir / "manifest.json").read_text(encoding="utf-8")
    )
    counts = np.zeros(len(SPLIT_CODES), dtype=np.int64)
    rk_parts: list[np.ndarray] = []
    cell_parts: list[np.ndarray] = []
    for shard in manifest["shards"]:
        with np.load(calibers_dataset_dir / shard["file"]) as data:
            gen_pt = np.asarray(data["gen_pt"], dtype=np.float64)
            gen_eta = np.asarray(data["gen_eta"], dtype=np.float64)
            reco_pt = np.asarray(data["reco_pt"], dtype=np.float64)
            split = np.asarray(data["split"])
            pass_dxy = np.asarray(data["pass_dxy"], dtype=np.uint8)
            dR = np.asarray(data["dR"], dtype=np.float32)
        keep = caliber.mask(cid, dR=dR, pass_dxy=pass_dxy)
        counts += np.bincount(
            split[keep].astype(np.int64), minlength=len(SPLIT_CODES)
        )[: len(SPLIT_CODES)]
        train = keep & (split == SPLIT_CODES["train"])
        rk_parts.append(_r_k(gen_pt[train], reco_pt[train]))
        cell_parts.append(_cell_of(gen_pt[train], gen_eta[train]))

    rk = np.concatenate(rk_parts) if rk_parts else np.empty(0, dtype=np.float64)
    cell = np.concatenate(cell_parts) if cell_parts else np.empty(0, dtype=np.int16)
    finite = np.isfinite(rk)
    rk_ok = rk[finite]
    cell_ok = cell[finite]
    cells = {}
    for i in range(N_ETA):
        for j in range(N_PT):
            index = i * N_PT + j
            cells[index] = _stats(rk_ok[cell_ok == index])
    return {
        "caliber": cid,
        "counts": counts,
        "all": _stats(rk_ok),
        "cells": cells,
        "outside": _stats(rk_ok[cell_ok < 0]),
        "n_nonfinite": int((~finite).sum()),
    }


def test_caliber_split_row_counts_exact(golden_calibers: dict, recomputed_caliber: dict):
    cid = recomputed_caliber["caliber"]
    expected = golden_calibers["n_rows"][cid]
    for split, code in SPLIT_CODES.items():
        assert int(recomputed_caliber["counts"][code]) == int(expected[split]), (
            cid,
            split,
        )
    assert int(recomputed_caliber["counts"].sum()) == int(expected["total"])


def test_caliber_train_all_statistics(golden_calibers: dict, recomputed_caliber: dict):
    cid = recomputed_caliber["caliber"]
    reference = golden_calibers["r_k"][cid]["all"]
    mine = recomputed_caliber["all"]
    assert mine["N"] == int(reference["N"])
    for field in ("med", "sigma68", "sigma_IQR", "f3", "f5"):
        assert mine[field] == pytest.approx(float(reference[field]), rel=RTOL, abs=0.0), field
    assert recomputed_caliber["n_nonfinite"] == int(
        golden_calibers["r_k"][cid]["n_nonfinite_dropped"]
    )


@pytest.mark.parametrize("index", [*range(N_ETA * N_PT)])
def test_caliber_cell_statistics(golden_calibers: dict, recomputed_caliber: dict, index: int):
    cid = recomputed_caliber["caliber"]
    reference = {
        int(c["cell"]): c for c in golden_calibers["r_k"][cid]["cells"]
    }[index]
    mine = recomputed_caliber["cells"][index]
    assert mine["N"] == int(reference["N"]), index
    for field in ("med", "sigma68", "sigma_IQR", "f3", "f5"):
        assert mine[field] == pytest.approx(float(reference[field]), rel=RTOL, abs=0.0), field


def test_caliber_outside_grid_statistics(golden_calibers: dict, recomputed_caliber: dict):
    cid = recomputed_caliber["caliber"]
    reference = golden_calibers["r_k"][cid]["outside"]
    mine = recomputed_caliber["outside"]
    assert mine["N"] == int(reference["N"])
    for field in ("med", "sigma68", "sigma_IQR", "f3", "f5"):
        assert mine[field] == pytest.approx(float(reference[field]), rel=RTOL, abs=0.0), field


def test_caliber_cell_counts_add_up(recomputed_caliber: dict):
    total = (
        sum(cell["N"] for cell in recomputed_caliber["cells"].values())
        + recomputed_caliber["outside"]["N"]
    )
    assert total == recomputed_caliber["all"]["N"]
