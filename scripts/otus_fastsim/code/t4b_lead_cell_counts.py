# -*- coding: utf-8 -*-
"""Lead cross-check: anchor-acceptance cell counts for each prior sample.

Purpose: independent evidence for why G4 per-cell results are (un)available.
Binning copied from dimuon_anchor\code\measure_anchor.py (via code/t4_anchorfit.py):
abseta = 0.5*(|eta1|+|eta2|), apt = 0.5*(pt1+pt2),
ETA_EDGES=[0,0.6,1.2,1.8,2.4], PT_EDGES=[3.5,5,8,15,40,200], searchsorted(side="right")-1, clip.
Muon acceptance applied first: |eta|<2.4 and pt>3.5 for BOTH muons.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ETA = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
WINDOW = {"jpsi": (2.60, 3.55), "psi2s": (3.50, 4.05), "ups1s": (9.10, 9.86)}

ZPRIOR = r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz"

SAMPLES = [
    ("jpsi_noFSR_zprior", ZPRIOR, "jpsi", "jpsi"),
    ("jpsi_FSR_v1", "D:/otus_program_data/otus_fastsim/priors/fsr_v1/jpsi_fsr_v1.npz", "", "jpsi"),
    ("psi2s_noFSR_zprior", ZPRIOR, "psi2s", "psi2s"),
    ("psi2s_FSR_v1", "D:/otus_program_data/otus_fastsim/priors/fsr_v1/psi2s_fsr_v1.npz", "", "psi2s"),
    ("ups1s_noFSR_T4E5", "D:/otus_program_data/otus_fastsim/priors/ups1s_v1.npz", "", "ups1s"),
    ("ups1s_noFSR_zprior", ZPRIOR, "ups1s", "ups1s"),
]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path, prefix, cols=("m", "pt1", "eta1", "pt2", "eta2")):
    z = np.load(path)
    return {c: z[(prefix + "__" + c) if prefix else c] for c in cols}


def counts(d, state):
    m, p1, e1, p2, e2 = d["m"], d["pt1"], d["eta1"], d["pt2"], d["eta2"]
    lo, hi = WINDOW[state]
    acc = (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4) & (p1 > 3.5) & (p2 > 3.5)
    inwin = acc & (m > lo) & (m < hi)
    abseta = 0.5 * (np.abs(e1[inwin]) + np.abs(e2[inwin]))
    apt = 0.5 * (p1[inwin] + p2[inwin])
    ie = np.clip(np.searchsorted(ETA, abseta, side="right") - 1, 0, 3)
    ip = np.clip(np.searchsorted(PT, apt, side="right") - 1, 0, 4)
    grid = np.zeros((4, 5), dtype=int)
    np.add.at(grid, (ie.astype(int), ip.astype(int)), 1)
    training = grid[:, 1:4]
    return {
        "n_rows": int(m.size),
        "n_both_abs_eta_lt_2p4": int(((np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)).sum()),
        "n_both_pt_gt_3p5": int(((p1 > 3.5) & (p2 > 3.5)).sum()),
        "n_accepted": int(acc.sum()),
        "n_accepted_in_window": int(inwin.sum()),
        "grid_ieta_x_ipt": grid.tolist(),
        "grid_columns": ["ipt0 pT 3.5-5", "ipt1 pT 5-8", "ipt2 pT 8-15", "ipt3 pT 15-40", "ipt4 pT 40-200"],
        "n_training_cells_ge500": int((training >= 500).sum()),
        "n_ipt4_cells_ge500": int((grid[:, 4] >= 500).sum()),
        "max_training_cell": int(training.max()),
        "mass_window_GeV": [lo, hi],
    }


out = {
    "task": "T4b G4 cross-check (Lead)",
    "purpose": "count of prior events per anchor cell after applying the dimuon_anchor muon acceptance",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4b_lead_cell_counts.py",
    "acceptance": "both muons: |eta|<2.4 and pt>3.5 GeV (same as dimuon_anchor / T4 E1 selection)",
    "binning_source": r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code\measure_anchor.py (ETA_EDGES/PT_EDGES, abseta/apt)",
    "anchor_fit_min_events": 500,
    "anchor_fit_min_events_source": "code/t4_anchorfit.py:120 (-2 if y.sum() < 500 -> fit=None, error='n_window<500')",
    "samples": {},
}

for name, path, prefix, state in SAMPLES:
    d = load(path, prefix)
    out["samples"][name] = {
        "path": path,
        "sha256": sha256(path),
        "state": state,
        "prefix": prefix,
        **counts(d, state),
    }

Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b").mkdir(parents=True, exist_ok=True)
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/lead_cell_counts.json")
p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print("wrote", p, p.stat().st_size, "B")
for k, v in out["samples"].items():
    print(f"{k:22s} rows={v['n_rows']:7d} acc_in_win={v['n_accepted_in_window']:6d} "
          f"cells>=500: train {v['n_training_cells_ge500']}/12 ipt4 {v['n_ipt4_cells_ge500']}/4 max_train={v['max_training_cell']}")
