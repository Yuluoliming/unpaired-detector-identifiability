# -*- coding: utf-8 -*-
"""Perfect-model calibration for metrics v2 (T7a J3 deliverable).

Produces verify/T7a/J3_calibration.json from synthetic data:
  * C1 f3 / C3 offset / C3 width / C4 z distributions for a perfect model
    (model draws from the same residual distribution as the truth);
  * C1 f5 calibration with a heavy-tailed truth (so that f5 is non-zero);
  * null check of the unbiased MMD^2 estimator on two independent samples
    from the same 3D distribution.

Run from the repo directory:
  .\.venv\Scripts\python.exe ..\code\t7a_j3_calibration.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1] / "repo"
sys.path.insert(0, str(REPO / "tests" / "unit"))
sys.path.insert(0, str(REPO / "src"))

from otus_fastsim import metrics as M  # noqa: E402
from test_metrics_v2 import synthetic_dataset, _evaluate  # noqa: E402

WORKSPACE = REPO.parent
OUT = WORKSPACE / "verify" / "T7a" / "J3_calibration.json"
SEED = 20261106
DATASET_TAG = 424242


def stats(values):
    defined = [float(v) for v in values if v is not None]
    n_total = len(values)
    if not defined:
        return {
            "n": 0,
            "n_total": n_total,
            "n_undefined": n_total,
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
    a = np.asarray(defined, dtype=np.float64)
    return {
        "n": int(a.size),
        "n_total": n_total,
        "n_undefined": n_total - int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)),
        "median": float(np.median(a)),
        "q05": float(np.percentile(a, 5.0)),
        "q16": float(np.percentile(a, 16.0)),
        "q84": float(np.percentile(a, 84.0)),
        "q95": float(np.percentile(a, 95.0)),
        "min": float(a.min()),
        "max": float(a.max()),
        "n_abs_gt_3": int(np.sum(np.abs(a) > 3.0)),
        "n_abs_gt_2": int(np.sum(np.abs(a) > 2.0)),
    }


def git_info():
    def run(*args):
        try:
            return subprocess.run(
                ["git", "-C", str(REPO), *args],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        except Exception:  # pragma: no cover - diagnostic only
            return None

    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
    }


def main() -> int:
    t0 = time.time()
    report = {
        "schema": "t7a_calibration/v1",
        "task": "T7a J3 perfect-model calibration of the PREREG_G2 metrics v2",
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_j3_calibration.py",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info(),
        "seed": SEED,
        "dataset_tag": DATASET_TAG,
        "grid": M.GRID_D4.describe(),
        "noise": ("model residuals are an independent draw from the same "
                  "distribution as the truth; half A and half B truth are "
                  "independent draws from that same distribution"),
        "runs": {},
    }

    # -- core: C1 f3, C3, C4 on 400 rows per cell -------------------------
    data = synthetic_dataset(seed=SEED, n_per_cell=400)
    res = _evaluate(data, components=("C1", "C3", "C4"), n_boot=40,
                    mmd_max_points=400)
    c1, c3, c4 = res["C1"], res["C3"], res["C4"]
    core = {
        "n_per_cell": 400,
        "n_cells": 40,
        "n_boot": 40,
        "mmd_max_points": 400,
        "c4_null_method": "permutation",
        "C1_f3_z": stats([c["f3"]["z"] for c in c1["cells"]]),
        "C1_f5_z": stats([c["f5"]["z"] for c in c1["cells"]]),
        "C1_f3_exceed_cells": int(c1["summary"]["n_cells_exceed_f3"]),
        "C1_f5_exceed_cells": int(c1["summary"]["n_cells_exceed_f5"]),
        "C1_f3_undefined_cells": [
            {"cell": c["cell"], "label": c["label"],
             "truth_f3": c["f3"]["truth"], "truth_a_f3": c["f3"]["truth_a_relative_to_b"],
             "s0_bootstrap": c["f3"]["s0_bootstrap"], "s0_floor": c["f3"]["s0_floor"],
             "s0_zero": c["f3"]["s0_zero"]}
            for c in c1["cells"] if c["f3"]["z"] is None
        ],
        "C3_offset_z": stats([c["offset"]["z"] for c in c3["cells"]]),
        "C3_width_z": stats([c["width_ratio"]["z"] for c in c3["cells"]]),
        "C3_exceed_cells": int(c3["summary"]["n_cells_exceed"]),
        "C4_z": stats([c["z"] for c in c4["cells"]]),
        "C4_z_values": [float(c["z"]) for c in c4["cells"]],
        "C4_summary": c4["summary"],
        "C1_f3_z_values": [None if c["f3"]["z"] is None else float(c["f3"]["z"])
                           for c in c1["cells"]],
        "C3_offset_z_values": [float(c["offset"]["z"]) for c in c3["cells"]],
        "C3_width_z_values": [float(c["width_ratio"]["z"]) for c in c3["cells"]],
    }
    report["runs"]["perfect_model_core"] = core

    # -- heavy-tail truth so that f5 is non-zero -------------------------
    tail = {"tail_frac": 0.02, "tail_scale": 6.0}
    data_tail = synthetic_dataset(seed=SEED + 5, n_per_cell=4000,
                                  truth_kwargs=tail, model_kwargs=tail)
    res_tail = _evaluate(data_tail, components=("C1",), n_boot=50)
    c1t = res_tail["C1"]
    report["runs"]["perfect_model_heavy_tail"] = {
        "n_per_cell": 4000,
        "truth_kwargs": tail,
        "model_kwargs": tail,
        "n_boot": 50,
        "mmd_max_points": 300,
        "C1_f3_z": stats([c["f3"]["z"] for c in c1t["cells"]]),
        "C1_f5_z": stats([c["f5"]["z"] for c in c1t["cells"]]),
        "C1_f3_exceed_cells": int(c1t["summary"]["n_cells_exceed_f3"]),
        "C1_f5_exceed_cells": int(c1t["summary"]["n_cells_exceed_f5"]),
        "truth_f3_first5": [float(c["f3"]["truth"]) for c in c1t["cells"][:5]],
        "truth_f5_first5": [float(c["f5"]["truth"]) for c in c1t["cells"][:5]],
    }

    # -- unbiased MMD^2 null on two independent same-distribution draws ---
    rng = np.random.default_rng(SEED)
    scales = np.array([0.017, 4.0e-3, 4.0e-3], float)
    null_vals, null_bw = [], []
    n_rep = 60
    for rep in range(n_rep):
        a = rng.standard_normal((400, 3)) * scales
        b = rng.standard_normal((400, 3)) * scales
        out = M.mmd2_unbiased(a, b, seed=SEED + rep, max_points=400)
        null_vals.append(float(out["mmd2"]))
        null_bw.append(float(out["bandwidth"]))
    null = np.asarray(null_vals, dtype=np.float64)
    se = float(null.std(ddof=1) / np.sqrt(null.size))
    report["runs"]["unbiased_mmd_null"] = {
        "n_rep": n_rep,
        "n_per_side": 400,
        "dim": 3,
        "scales": scales.tolist(),
        "mean": float(null.mean()),
        "se": se,
        "z_mean": float(null.mean() / se) if se > 0 else None,
        "std": float(null.std(ddof=1)),
        "median": float(np.median(null)),
        "min": float(null.min()),
        "max": float(null.max()),
        "bandwidth_median": float(np.median(null_bw)),
        "values": null_vals,
    }

    report["timing_seconds"] = {"total": float(time.time() - t0)}
    report["notes"] = [
        "Synthetic calibration only; the real-data zero reference is bootstrapped "
        "on events in g2_evaluate (C1/C2/C3) and permuted in C4.",
        "C1 f5 is undefined for a purely Gaussian truth at this sample size: "
        "the 5 sigma68 threshold sits in the far tail, so truth f5 is 0 and "
        "s0 is 0 in every cell. The heavy-tail run makes f5 non-zero and is the "
        "meaningful f5 calibration.",
        "One C1 f3 cell in the core run has s0_zero=true (truth f3 = 0, "
        "zero-reference f3 = 0); its z is undefined and excluded from the "
        "z distribution (n_undefined records it).",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({
        "out": str(OUT),
        "core": {k: core[k] for k in (
            "C1_f3_z", "C1_f5_z", "C1_f3_exceed_cells", "C3_offset_z",
            "C3_width_z", "C3_exceed_cells", "C4_z")},
        "heavy_tail": {k: report["runs"]["perfect_model_heavy_tail"][k] for k in (
            "C1_f3_z", "C1_f5_z", "C1_f3_exceed_cells", "C1_f5_exceed_cells")},
        "mmd_null": {k: report["runs"]["unbiased_mmd_null"][k] for k in (
            "mean", "se", "z_mean", "n_rep")},
        "seconds": report["timing_seconds"]["total"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
