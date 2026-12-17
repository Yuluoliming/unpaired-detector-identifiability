import sys
from pathlib import Path
import numpy as np
ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
sys.path.insert(0, str(ROOT / "code"))
from ml import fisher_rank as fr
from measure_anchor import ETA_EDGES, PT_EDGES

cell = (ETA_EDGES[0], ETA_EDGES[1], PT_EDGES[0], PT_EDGES[1])
truth = fr.cell_truth(fr.M0 - 0.15, fr.M0 + 0.15, cell)
for i in (2, 3):
    for frac in (0.05, 0.1, 0.2, 0.5, 1.0):
        h = fr.THETA0[i] * frac
        vals = []
        for seed in range(5, 13):
            tp = fr.THETA0.copy(); tp[i] += h
            tm = fr.THETA0.copy(); tm[i] -= h
            vals.append((fr.predict_width_per_event(truth, tp, seed=seed) - fr.predict_width_per_event(truth, tm, seed=seed)) / (2*h))
        print(fr.NAMES[i], "frac", frac, "mean", np.mean(vals), "std", np.std(vals), "min", min(vals), "max", max(vals))
