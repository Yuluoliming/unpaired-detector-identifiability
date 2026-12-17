# -*- coding: utf-8 -*-
"""Data side of the network route's own Z statistic (probe, sandbox).

The statistic (design draft section 5; Ziqing 2026-12-03: the route defines its own statistics, with reasons):
  pairs      opposite sign, exactly two muons in the event, both in the data set's own acceptance (pT > 3.5 GeV,
             |eta| < 2.4).  NO anchor-grid cell and NO further pT threshold: a threshold on the corrected pT in the
             middle of the Z's pT spectrum (the grid's 40 GeV edge) is a selection that moves with the correction.
  rows       (eta+, phi+, eta-, phi-) of the two muons' reconstructed directions, 8 x 12 x 8 x 12 bins: a pair's row
             does not depend on any pT, so it does not move with the correction.
  window     a smooth window in mass, s(m) = sigmoid((m - 81) / TAU) x sigmoid((101 - m) / TAU), TAU = 0.25 GeV:
             the frozen window's edges (81, 101) made differentiable.
  statistic  the s-weighted mean mass of the row.
Sums are kept in ten folds by event (event_id mod 10), so any train / held-out share can be formed afterwards.
Per fold and row: sum s, s x, s x^2, s^2, s^2 x, s^2 x^2  (x = m - 91.1876).

Known answer KD1 (written before the run): with TAU -> 0 (a hard window, computed alongside) and restricted to the
six Z cells, the summed count equals ../2026-12-03_phi_map/map_data_Z.npz's (4,657,339 pairs) exactly.
usage: python -B nc_data.py -> nc_data_Z.npz, nc_data.json
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
sys.stdout.reconfigure(encoding="utf-8")

NE, NP, NF = 8, 12, 10
NBIN = NE * NP * NE * NP
M0, LO, HI, TAU = 91.1876, 81.0, 101.0, 0.25
ZCELLS = (4, 8, 9, 13, 14, 19)


def soft(m):
    return 1.0 / ((1.0 + np.exp(-(m - LO) / TAU)) * (1.0 + np.exp(-(HI - m) / TAU)))


def main():
    from otus_fastsim.anchors import cells as grid
    t0 = time.time()
    out = np.zeros((NF, NBIN, 6))
    n_hard_zcells = 0
    n_soft = 0.0
    for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1", "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            keep = (np.asarray(d["nMuon"]) == 2) & (m >= LO - 4.0) & (m < HI + 4.0)
            v = {k: np.asarray(d[k])[keep].astype(np.float64) for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1")}
            ev = np.asarray(d["event_id"])[keep]
            m = m[keep]
        acc = (v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4)
        v, m, ev = {k: y[acc] for k, y in v.items()}, m[acc], ev[acc]
        cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
        n_hard_zcells += int((np.isin(cell, ZCELLS) & (m >= LO) & (m < HI)).sum())
        ie = lambda e: np.clip(np.floor((e + 2.4) / 0.6).astype(np.int64), 0, NE - 1)
        jb = lambda f: np.clip(np.floor((f + np.pi) / (np.pi / 6.0)).astype(np.int64), 0, NP - 1)
        pos1 = v["q1"] > 0
        iep, ien = np.where(pos1, ie(v["eta1"]), ie(v["eta2"])), np.where(pos1, ie(v["eta2"]), ie(v["eta1"]))
        jp, jn = np.where(pos1, jb(v["phi1"]), jb(v["phi2"])), np.where(pos1, jb(v["phi2"]), jb(v["phi1"]))
        idx = (ev % NF) * NBIN + ((iep * NP + jp) * NE + ien) * NP + jn
        s = soft(m)
        x = m - M0
        n_soft += float(s.sum())
        for a, w in enumerate((s, s * x, s * x * x, s * s, s * s * x, s * s * x * x)):
            out[:, :, a] += np.bincount(idx, weights=w, minlength=NF * NBIN).reshape(NF, NBIN)
    ref = float(np.load(os.path.join(PROBES, "2026-12-03_phi_map", "map_data_Z.npz"))["sums"][..., 0].sum())
    kd1 = n_hard_zcells - ref
    print("soft-window pairs (sum s) %.0f ; hard window inside the six Z cells %d (map_data_Z: %.0f, difference %g) ; folds %s ; %.0f s"
          % (n_soft, n_hard_zcells, ref, kd1, " ".join("%.0f" % f for f in out[:, :, 0].sum(axis=1)), time.time() - t0))
    np.savez(os.path.join(HERE, "nc_data_Z.npz"), sums=out, tau=TAU, lo=LO, hi=HI)
    with open(os.path.join(HERE, "nc_data.json"), "w", encoding="utf-8") as f:
        json.dump({"KD1_difference": kd1, "KD1_pass": bool(kd1 == 0), "sum_s": n_soft, "n_hard_zcells": n_hard_zcells, "wall_s": time.time() - t0}, f, indent=1)


if __name__ == "__main__":
    main()
