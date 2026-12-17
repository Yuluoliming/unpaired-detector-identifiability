# -*- coding: utf-8 -*-
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1] / "repo"
sys.path.insert(0, str(REPO / "tests" / "unit"))
sys.path.insert(0, str(REPO / "src"))
import test_metrics_v2 as T  # noqa: E402
from otus_fastsim import metrics as M  # noqa: E402

data = T.synthetic_dataset(seed=20261106, n_per_cell=400)
for name in ("truth_a", "truth_b", "model"):
    rk = data[name]["r_k"]
    print(name, "n", rk.size, "min", float(rk.min()), "max", float(rk.max()), "std", float(rk.std()))
    st = M.sample_stats(rk[data["cells_a" if name != "truth_b" else "cells_b"] == 0])
    print("  cell0", st)
c = data["cells_b"]
rb = data["truth_b"]["r_k"]
print("unique cells", np.unique(c).size, "cell0 n", int((c==0).sum()))
print("cell0 rk head", rb[c==0][:5])
