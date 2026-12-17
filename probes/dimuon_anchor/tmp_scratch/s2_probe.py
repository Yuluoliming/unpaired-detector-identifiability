import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
sys.path.insert(0, str(ROOT / "code"))
from ml import fisher_rank as fr
from measure_anchor import ETA_EDGES, PT_EDGES

t0 = time.time()
cell = (ETA_EDGES[0], ETA_EDGES[1], PT_EDGES[0], PT_EDGES[1])
truth = fr.cell_truth(fr.M0 - 0.15, fr.M0 + 0.15, cell)
print("load", time.time() - t0, "n", truth["tpt"].size)

for fn in (fr.predict_width, fr.predict_width_per_event):
    t1 = time.time()
    w = fn(truth, fr.THETA0, seed=5)
    print(fn.__name__, w * 1000, "MeV", time.time() - t1, "s")

# central differences for all four parameters, one seed
for i, name in enumerate(fr.NAMES):
    h = max(abs(fr.THETA0[i]) * 0.05, 1e-6)
    tp = fr.THETA0.copy(); tp[i] += h
    tm = fr.THETA0.copy(); tm[i] -= h
    t1 = time.time()
    wp = fr.predict_width_per_event(truth, tp, seed=5)
    wm = fr.predict_width_per_event(truth, tm, seed=5)
    print(name, "h", h, "J", (wp - wm) / (2 * h), "dW_MeV", (wp - wm) * 1000, "t", time.time() - t1)
