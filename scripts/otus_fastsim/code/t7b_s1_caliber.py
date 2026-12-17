# -*- coding: utf-8 -*-
"""T7b S1: caliber row counts, golden values and the B -> B' effect (val only).

Outputs
-------
work/derived/caliber_Bprime/golden_values_Bprime_Aprime.json
    row counts per split for A' and B', and the train-split r_k statistics
    (all rows, the 20 D4 cells and the outside region) for both calibers.
repo/tests/golden/golden_values_Bprime_Aprime.json
    identical copy used by the data tests (CI).
verify/T7b/S1_caliber_effect.json
    the quantified effect of tightening the legacy B caliber to B', measured on
    the val split of sim12353_muons_v1, plus the A'/B' row counts of the four
    cross-process datasets.

The row masks come exclusively from otus_fastsim.caliber (T7b S1 requirement).
The script reads the train and val splits only; the test split is counted from
the existing split column but no test residual is inspected or stored (R3).
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
REPO = WORKSPACE / "repo"
sys.path.insert(0, str(REPO / "src"))

from otus_fastsim import caliber, metrics  # noqa: E402

DATASET_DIR = Path(r"D:\otus_program_data\otus_fastsim\datasets") / "sim12353_muons_v1"
CROSSPROC_DIR = Path(r"D:\otus_program_data\otus_fastsim\datasets") / "sim1235x_muons_full_v1"
VERIFY_DIR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b"
DERIVED_DIR = Path(r"D:\otus_program_data\otus_fastsim\derived") / "caliber_Bprime"
GOLDEN_COPY = REPO / "tests" / "golden" / "golden_values_Bprime_Aprime.json"

SPLITS = {"train": 0, "val": 1, "test": 2}
SPLIT_NAMES = {v: k for k, v in SPLITS.items()}
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
N_ETA = len(ETA_EDGES) - 1
N_PT = len(PT_EDGES) - 1
CROSSPROC_RECORDS = ("12354", "12355", "12356", "12357")
CALIBERS = ("Aprime", "Bprime")
COMPONENTS = ("r_k", "d_eta", "d_phi")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO), *args], text=True, encoding="utf-8"
    ).strip()


def stats(values: np.ndarray) -> dict:
    """med / sigma68 / sigma_IQR / f3 / f5 (t3_common definitions)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"N": 0, "med": None, "sigma68": None, "sigma_IQR": None, "f3": None, "f5": None}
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
        "sigma_IQR": float(siqr),
        "f3": f3,
        "f5": f5,
    }


def cell20(gen_pt: np.ndarray, gen_eta: np.ndarray) -> np.ndarray:
    ie = np.searchsorted(ETA_EDGES, np.abs(gen_eta), side="right") - 1
    ip = np.searchsorted(PT_EDGES, gen_pt, side="right") - 1
    ok = (ie >= 0) & (ie < N_ETA) & (ip >= 0) & (ip < N_PT)
    return np.where(ok, ie * N_PT + ip, -1).astype(np.int16)


def r_k(gen_pt: np.ndarray, reco_pt: np.ndarray) -> np.ndarray:
    out = np.full(gen_pt.shape, np.nan, dtype=np.float64)
    return np.divide(gen_pt, reco_pt, out=out, where=reco_pt != 0.0) - 1.0


def load_shards(dataset_dir: Path, columns: list[str]) -> dict[str, np.ndarray]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    parts: dict[str, list[np.ndarray]] = {key: [] for key in columns}
    for shard in manifest["shards"]:
        with np.load(dataset_dir / shard["file"]) as data:
            for key in columns:
                parts[key].append(np.asarray(data[key]))
    return {key: np.concatenate(values) for key, values in parts.items()}


def main() -> int:
    t0 = time.time()
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_COPY.parent.mkdir(parents=True, exist_ok=True)

    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    data = load_shards(
        DATASET_DIR,
        [
            "split",
            "pass_dxy",
            "dR",
            "gen_pt",
            "gen_eta",
            "gen_phi",
            "gen_charge",
            "reco_pt",
            "reco_eta",
            "reco_phi",
        ],
    )
    split = np.asarray(data["split"], dtype=np.int64)
    n_total = int(split.size)
    print(f"loaded {n_total} rows from {DATASET_DIR}")

    masks = {cid: caliber.mask_from_mapping(data, cid) for cid in caliber.caliber_ids()}
    counts = {cid: {name: int(np.count_nonzero(masks[cid] & (split == code))) for name, code in SPLITS.items()} for cid in caliber.caliber_ids()}
    for cid in caliber.caliber_ids():
        counts[cid]["total"] = int(np.count_nonzero(masks[cid]))
    counts["_all_rows"] = {"total": n_total}
    print(json.dumps({cid: counts[cid] for cid in CALIBERS}, ensure_ascii=False))

    # ---- golden values: train r_k statistics for A' and B' -------------------
    train = split == SPLITS["train"]

    golden = {
        "dataset": DATASET_DIR.name,
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7b_s1_caliber.py",
        "generated_at_utc": utc_now(),
        "git_commit": commit,
        "git_dirty": dirty,
        "definition": {cid: caliber.describe(cid) for cid in CALIBERS},
        "dR_comparison": "float64(stored float32 dR) < 0.01",
        "split_column": {
            "name": "split",
            "rule": "event % 10 == 0 -> test, == 1 -> val, else train",
            "codes": SPLITS,
        },
        "n_rows": {cid: counts[cid] for cid in CALIBERS},
        "r_k": {},
        "grid": {
            "eta_edges": ETA_EDGES.tolist(),
            "pt_edges": PT_EDGES.tolist(),
            "cell_index": "eta_bin * 5 + pt_bin, -1 outside",
        },
    }

    for cid in CALIBERS:
        keep = masks[cid] & train
        gen_pt = np.asarray(data["gen_pt"][keep], dtype=np.float64)
        gen_eta = np.asarray(data["gen_eta"][keep], dtype=np.float64)
        reco_pt = np.asarray(data["reco_pt"][keep], dtype=np.float64)
        values = r_k(gen_pt, reco_pt)
        cells = cell20(gen_pt, gen_eta)
        finite = np.isfinite(values)
        v_ok, c_ok = values[finite], cells[finite]
        cell_entries = []
        for i in range(N_ETA):
            for j in range(N_PT):
                index = i * N_PT + j
                entry = stats(v_ok[c_ok == index])
                entry.update(
                    {
                        "cell": index,
                        "eta_bin": i,
                        "pt_bin": j,
                        "eta_range": [float(ETA_EDGES[i]), float(ETA_EDGES[i + 1])],
                        "pt_range": [float(PT_EDGES[j]), float(PT_EDGES[j + 1])],
                    }
                )
                cell_entries.append(entry)
        outside = stats(v_ok[c_ok < 0])
        outside["cell"] = -1
        golden["r_k"][cid] = {
            "sample": "train",
            "definition": "r_k = gen_pt / reco_pt - 1; non-finite rows dropped",
            "n_nonfinite_dropped": int((~finite).sum()),
            "all": stats(v_ok),
            "cells": cell_entries,
            "outside": outside,
        }
        print(f"golden {cid}: train rows {int(keep.sum())}, used {int(v_ok.size)}")

    # ---- B -> B' effect on the val split ------------------------------------
    val = split == SPLITS["val"]
    val_idx = np.where(val)[0]
    val_resid = {
        "r_k": r_k(
            np.asarray(data["gen_pt"][val], dtype=np.float64),
            np.asarray(data["reco_pt"][val], dtype=np.float64),
        ),
        "d_eta": np.asarray(data["reco_eta"][val], dtype=np.float64)
        - np.asarray(data["gen_eta"][val], dtype=np.float64),
        "d_phi": metrics._fold_phi(
            np.asarray(data["reco_phi"][val], dtype=np.float64)
            - np.asarray(data["gen_phi"][val], dtype=np.float64)
        ),
    }
    val_cells = metrics.cell_index(
        np.asarray(data["gen_pt"][val], dtype=np.float64),
        np.asarray(data["gen_eta"][val], dtype=np.float64),
        np.asarray(data["gen_charge"][val]),
        metrics.GRID_D4,
    )
    b_mask = masks["B"][val]
    bp_mask = masks["Bprime"][val]
    print(
        "val: B rows %d, B' rows %d, removed %d"
        % (int(b_mask.sum()), int(bp_mask.sum()), int((b_mask & ~bp_mask).sum()))
    )

    cells_out = []
    tail3_total = tail3_removed = tail5_total = tail5_removed = 0
    for cell in range(metrics.GRID_D4.n_cells):
        cell_rows = val_cells == cell
        b_cell = cell_rows & b_mask
        bp_cell = cell_rows & bp_mask
        removed = b_cell & ~bp_mask
        entry = {
            "cell": cell,
            "label": metrics.GRID_D4.cell_label(cell) if hasattr(metrics.GRID_D4, "cell_label") else None,
            "N_B": int(b_cell.sum()),
            "N_Bprime": int(bp_cell.sum()),
            "n_removed": int(removed.sum()),
            "removed_fraction": float(removed.sum() / b_cell.sum()) if b_cell.sum() else None,
            "components": {},
        }
        for comp in COMPONENTS:
            values = val_resid[comp]
            s_b = stats(values[b_cell])
            s_bp = stats(values[bp_cell])
            entry["components"][comp] = {
                "B": s_b,
                "Bprime": s_bp,
                "delta_med": None if s_b["med"] is None or s_bp["med"] is None else s_bp["med"] - s_b["med"],
                "delta_sigma68": None if s_b["sigma68"] is None or s_bp["sigma68"] is None else s_bp["sigma68"] - s_b["sigma68"],
                "delta_f3": None if s_b["f3"] is None or s_bp["f3"] is None else s_bp["f3"] - s_b["f3"],
                "delta_f5": None if s_b["f5"] is None or s_bp["f5"] is None else s_bp["f5"] - s_b["f5"],
            }
        # tail membership relative to the B-caliber truth in this cell
        rk_b = val_resid["r_k"][b_cell]
        rk_b = rk_b[np.isfinite(rk_b)]
        if rk_b.size:
            q16, q50, q84 = np.percentile(rk_b, [16.0, 50.0, 84.0])
            s68 = 0.5 * (float(q84) - float(q16))
            removed_vals = val_resid["r_k"][removed]
            removed_vals = removed_vals[np.isfinite(removed_vals)]
            if s68 > 0.0:
                t3 = int(np.count_nonzero(np.abs(rk_b - q50) > 3.0 * s68))
                t5 = int(np.count_nonzero(np.abs(rk_b - q50) > 5.0 * s68))
                r3 = int(np.count_nonzero(np.abs(removed_vals - q50) > 3.0 * s68))
                r5 = int(np.count_nonzero(np.abs(removed_vals - q50) > 5.0 * s68))
            else:
                t3 = t5 = r3 = r5 = 0
            entry["tail"] = {
                "cell_med_rk_B": float(q50),
                "cell_sigma68_rk_B": s68,
                "n_tail3_B": t3,
                "n_tail3_removed": r3,
                "tail3_removed_fraction": (r3 / t3) if t3 else None,
                "n_tail5_B": t5,
                "n_tail5_removed": r5,
                "tail5_removed_fraction": (r5 / t5) if t5 else None,
            }
            tail3_total += t3
            tail3_removed += r3
            tail5_total += t5
            tail5_removed += r5
        cells_out.append(entry)

    global_b = {comp: stats(val_resid[comp][b_mask]) for comp in COMPONENTS}
    global_bp = {comp: stats(val_resid[comp][bp_mask]) for comp in COMPONENTS}
    removed_all = b_mask & ~bp_mask
    removed_frac = float(removed_all.sum() / b_mask.sum())
    effect = {
        "dataset": DATASET_DIR.name,
        "split": "val",
        "definition": {cid: caliber.describe(cid) for cid in ("A", "B", "Aprime", "Bprime")},
        "n_val_rows": int(val.sum()),
        "n_B": int(b_mask.sum()),
        "n_Bprime": int(bp_mask.sum()),
        "n_removed": int(removed_all.sum()),
        "removed_fraction_of_B": removed_frac,
        "global": {
            comp: {
                "B": global_b[comp],
                "Bprime": global_bp[comp],
                "delta_med": global_bp[comp]["med"] - global_b[comp]["med"],
                "delta_sigma68": global_bp[comp]["sigma68"] - global_b[comp]["sigma68"],
                "delta_f3": global_bp[comp]["f3"] - global_b[comp]["f3"],
                "delta_f5": global_bp[comp]["f5"] - global_b[comp]["f5"],
            }
            for comp in COMPONENTS
        },
        "tails": {
            "definition": "per D4 x charge cell, B-caliber val r_k med / sigma68; removed rows counted in the |r_k - med| > 3 sigma68 (5 sigma68) tails",
            "n_tail3_B": tail3_total,
            "n_tail3_removed": tail3_removed,
            "tail3_removed_fraction": (tail3_removed / tail3_total) if tail3_total else None,
            "n_tail5_B": tail5_total,
            "n_tail5_removed": tail5_removed,
            "tail5_removed_fraction": (tail5_removed / tail5_total) if tail5_total else None,
            "removed_fraction_in_tail3_of_removed": (tail3_removed / removed_all.sum()) if removed_all.sum() else None,
        },
        "cells": cells_out,
        "dR_boundary": {
            "note": "rows of the whole dataset whose stored float32 dR lies in narrow windows around 0.01; documents the float32 -> float64 boundary",
            "n_dR_eq_float32_0p01": int(np.count_nonzero(np.asarray(data["dR"], dtype=np.float32) == np.float32(0.01))),
            "n_0p0099_to_0p01": int(np.count_nonzero((np.asarray(data["dR"], dtype=np.float64) >= 0.0099) & (np.asarray(data["dR"], dtype=np.float64) < 0.01))),
            "n_0p01_to_0p0101": int(np.count_nonzero((np.asarray(data["dR"], dtype=np.float64) >= 0.01) & (np.asarray(data["dR"], dtype=np.float64) < 0.0101))),
        },
    }

    # ---- cross-process row counts ------------------------------------------
    cross = {}
    record_dirs = {}
    for path in sorted(CROSSPROC_DIR.iterdir()):
        if path.is_dir() and (path / "manifest.json").is_file():
            record_dirs[path.name.split("_")[0]] = path
    for record in CROSSPROC_RECORDS:
        directory = record_dirs[record]
        parts = load_shards(directory, ["pass_dxy", "dR"])
        cross[record] = {}
        for cid in caliber.caliber_ids():
            keep = caliber.mask(cid, dR=parts["dR"], pass_dxy=parts["pass_dxy"])
            cross[record][cid] = int(np.count_nonzero(keep))
        cross[record]["rows"] = int(parts["dR"].size)
        print(f"crossproc {record}: rows {parts['dR'].size}, B' {cross[record]['Bprime']}, A' {cross[record]['Aprime']}")

    payload = {
        "task": "T7b S1 caliber effect and row counts",
        "schema": "t7b_s1_caliber/v1",
        "created_utc": utc_now(),
        "provenance": {
            "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7b_s1_caliber.py",
            "git_commit": commit,
            "git_dirty": dirty,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "caliber_module_sha256": sha256_file(REPO / "src" / "otus_fastsim" / "caliber.py"),
        },
        "n_rows_12353": {cid: counts[cid] for cid in caliber.caliber_ids()},
        "n_rows_12353_all": {"total": n_total},
        "n_rows_crossproc": cross,
        "effect_val": effect,
        "seconds": time.time() - t0,
    }

    golden_path = DERIVED_DIR / "golden_values_Bprime_Aprime.json"
    golden_path.write_text(json.dumps(golden, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    GOLDEN_COPY.write_text(json.dumps(golden, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    payload["golden"] = {
        "path": str(golden_path.relative_to(WORKSPACE)),
        "copy": str(GOLDEN_COPY.relative_to(WORKSPACE)),
        "sha256": sha256_file(golden_path),
        "bytes": golden_path.stat().st_size,
    }
    effect_path = VERIFY_DIR / "S1_caliber_effect.json"
    effect_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {effect_path} ({effect_path.stat().st_size} B)")
    print(f"wrote {golden_path} ({golden_path.stat().st_size} B)")
    print("seconds %.1f" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
