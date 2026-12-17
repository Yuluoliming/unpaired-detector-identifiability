# -*- coding: utf-8 -*-
"""Stage 1 of the Upsilon interval table above the trigger steps (2026-12-01).

Builds the same-sign and opposite-sign histograms per onia cell with the trigger steps applied
(soft muon pT >= 8, hard muon pT >= 13 GeV), on one mass grid spanning the three Upsilon lines.
No window and no control band is chosen here; this only stores the histograms and the counts.
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
sys.path.insert(0, os.path.join(ROOT, "src"))
from otus_fastsim.anchors import cells as grid  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets")
EDGES = np.arange(8.90, 10.9001, 0.02)
CELLS = grid.ONIA_CELLS
POLES = {"1S": 9.46030, "2S": 10.02326, "3S": 10.35520}


def main():
    nb = EDGES.size - 1
    os_h = np.zeros((len(CELLS), nb))
    ss_h = np.zeros((len(CELLS), nb))
    cnt = {"pairs": 0, "nmuon2": 0, "in_range": 0, "above_steps": 0, "above_steps_in_range": 0,
           "above_steps_ongrid": 0, "below_steps_in_range": 0}
    for folder, tag in (("dimuon_pairs_v1", "os"), ("dimuon_pairs_ss_v1", "ss")):
        for p in sorted(glob.glob(os.path.join(D, folder, "part-*.npz"))):
            with np.load(p) as d:
                m = np.asarray(d["m"], dtype=np.float64)
                nm = np.asarray(d["nMuon"])
                v = {k: np.asarray(d[k], dtype=np.float64) for k in ("pt1", "eta1", "pt2", "eta2")}
            sel2 = nm == 2
            a = grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])
            m_lo = np.minimum(v["pt1"], v["pt2"])
            m_hi = np.maximum(v["pt1"], v["pt2"])
            steps = (m_lo >= 8.0) & (m_hi >= 13.0)
            inr = (m >= EDGES[0]) & (m < EDGES[-1])
            cnt["pairs"] += int(m.size)
            cnt["nmuon2"] += int(sel2.sum())
            cnt["in_range"] += int((sel2 & inr).sum())
            cnt["above_steps"] += int((sel2 & steps).sum())
            cnt["above_steps_in_range"] += int((sel2 & steps & inr).sum())
            cnt["below_steps_in_range"] += int((sel2 & ~steps & inr).sum())
            ongrid = (a["cell"] >= 0)
            cnt["above_steps_ongrid"] += int((sel2 & steps & ongrid).sum())
            h = os_h if tag == "os" else ss_h
            for j, (ie, ip) in enumerate(CELLS):
                sel = sel2 & steps & ongrid & (a["ieta"] == ie) & (a["ipt"] == ip) & inr
                if sel.any():
                    h[j] += np.histogram(m[sel], bins=EDGES)[0]
    np.savez_compressed(os.path.join(HERE, "ups_hist_steps.npz"), os=os_h, ss=ss_h, edges=EDGES)
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    out = {"edges": [float(EDGES[0]), float(EDGES[-1]), 0.02], "cells": [list(map(int, q)) for q in CELLS],
           "counts": cnt, "poles": POLES, "per_cell_os": os_h.sum(axis=1).tolist(),
           "per_cell_ss": ss_h.sum(axis=1).tolist(),
           "total_os": float(os_h.sum()), "total_ss": float(ss_h.sum())}
    os_t, ss_t = os_h.sum(axis=0), ss_h.sum(axis=0)
    out["lines"] = {}
    for name, pole in POLES.items():
        band = np.abs(c - pole) < 0.20
        m_os = float(os_t[band].sum())
        m_ss = float(ss_t[band].sum())
        out["lines"][name] = {"pole": pole, "os_in_0p2": m_os, "ss_in_0p2": m_ss,
                              "osss_ratio": (m_os / m_ss) if m_ss else None,
                              "peak_bin": float(c[band][int(np.argmax(os_t[band]))])}
    with open(os.path.join(HERE, "ups_steps_counts.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"counts": cnt, "total_os": out["total_os"], "total_ss": out["total_ss"],
                      "lines": out["lines"]}, indent=1))


if __name__ == "__main__":
    main()
