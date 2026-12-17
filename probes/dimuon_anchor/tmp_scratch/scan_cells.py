import json, sys
from pathlib import Path
import numpy as np

DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
from measure_anchor import ETA_EDGES, PT_EDGES

M0 = 3.0969
WINDOWS = {
    "jpsi_sample":    (2.55, 3.50),
    "jpsi_fit_insample": (2.60, 3.50),
    "jpsi_core":      (M0 - 0.15, M0 + 0.15),
    "jpsi_350_355":   (3.50, 3.55),
    "psi2s":          (3.50, 4.10),
    "ups1s":          (9.00, 9.92),
}
counts = {w: np.zeros((4, 5), dtype=np.int64) for w in WINDOWS}
files = sorted(DSET.glob("part-*.npz"))
print(len(files), "shards", flush=True)
for f in files:
    with np.load(f) as z:
        m = z["m"]
        pt1 = z["pt1"].astype(np.float64); pt2 = z["pt2"].astype(np.float64)
        e1 = z["eta1"].astype(np.float64); e2 = z["eta2"].astype(np.float64)
    abseta = 0.5 * (np.abs(e1) + np.abs(e2))
    apt = 0.5 * (pt1 + pt2)
    ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, 3)
    ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, 4)
    cell = ie * 5 + ip
    for w, (lo, hi) in WINDOWS.items():
        sel = (m >= lo) & (m < hi)
        counts[w] += np.bincount(cell[sel], minlength=20).reshape(4, 5)
    print(f.name, "done", flush=True)

out = {w: c.tolist() for w, c in counts.items()}
(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_scratch\cell_counts_full.json")).write_text(json.dumps(out, indent=1))
for w, c in counts.items():
    print(w, int(c.sum()))
    for ie in range(4):
        print("   " + " ".join(f"{c[ie, ip]:9d}" for ip in range(5)))
