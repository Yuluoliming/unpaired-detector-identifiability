# -*- coding: utf-8 -*-
"""Scratch: inspect the perfect-model calibration cells (J3, not a deliverable)."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "repo"
sys.path.insert(0, str(REPO / "tests" / "unit"))
sys.path.insert(0, str(REPO / "src"))

import test_metrics_v2 as T  # noqa: E402

data = T.synthetic_dataset(seed=20261106, n_per_cell=400)
result = T._evaluate(data, n_boot=40, mmd_max_points=400)
for comp in ("C1", "C3", "C4"):
    section = result[comp]
    for cell in section["cells"]:
        if comp == "C1":
            for tail in ("f3", "f5"):
                if cell[tail]["z"] is None:
                    print("C1", cell["cell"], tail, json.dumps({k: cell[tail][k] for k in
                          ("model", "truth", "delta", "mu0", "s0_bootstrap", "s0_floor", "s0", "s0_zero", "n_boot_valid")}, sort_keys=True))
        elif comp == "C3":
            for key in ("offset", "width_ratio"):
                if cell[key]["z"] is None:
                    print("C3", cell["cell"], key, json.dumps({k: cell[key][k] for k in
                          ("value", "mu0", "s0", "s0_zero", "n_boot_valid")}, sort_keys=True))
        else:
            if cell.get("z") is None:
                print("C4", cell["cell"], json.dumps({k: cell.get(k) for k in
                      ("mmd2_model", "mmd2_zero", "mu0", "s0", "s0_zero", "n_a", "n_b")}, sort_keys=True))
print("TIMING", json.dumps(result["timing_seconds"], sort_keys=True))
