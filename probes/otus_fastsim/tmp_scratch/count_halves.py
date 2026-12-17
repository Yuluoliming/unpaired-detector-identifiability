from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ds = Path(r"D:\otus_program_data\otus_fastsim\datasets") / "sim12353_muons_v1"
ETA = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
shards = sorted(ds.glob("part-*.npz"))
counts = {"A": np.zeros(40, dtype=np.int64), "B": np.zeros(40, dtype=np.int64)}
tot = {"A": 0, "B": 0}
for sh in shards:
    with np.load(sh, allow_pickle=False) as z:
        ev = z["event"]
        gq = z["gen_charge"]
        gp = z["gen_pt"]
        ge = z["gen_eta"]
        mask_sel = (z["dR"] < 0.1) & (z["pass_dxy"] == 1)
    for name, half in (("A", 1), ("B", 11)):
        sel = (ev % 20 == half) & mask_sel
        q = gq[sel].astype(np.int64)
        pt = gp[sel]
        eta = np.abs(ge[sel])
        eta_bin = np.digitize(eta, ETA[1:-1])
        pt_bin = np.digitize(pt, PT[1:-1])
        cell = ((eta_bin * 5 + pt_bin) * 2 + (q != 1).astype(np.int64))
        counts[name] += np.bincount(cell, minlength=40)
        tot[name] += int(sel.sum())
out = {"dataset": str(ds), "rows_A": tot["A"], "rows_B": tot["B"],
       "cells_A": counts["A"].tolist(), "cells_B": counts["B"].tolist(),
       "min_cell_A": int(counts["A"].min()), "min_cell_B": int(counts["B"].min())}
print(json.dumps(out, indent=1)[:2000])
(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch\val_half_cell_counts.json")).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
