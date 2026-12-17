# -*- coding: utf-8 -*-
"""Data side of the J/psi rows for the JOINT training of the fields (J/psi and Z together).  Probe, sandbox; CPU.

Ziqing 2026-12-03: the programme is "J/psi and Z train the network / the fit together, then interpolate to
Upsilon(1S) and psi(2S), then try Z'".  The fields of probes/2026-12-03_network_chain were trained on Z rows only.
This script makes the J/psi rows, with the same construction as nc_data.py (Z):
  pairs      opposite sign, exactly two muons, both in acceptance (pT > 3.5 GeV, |eta| < 2.4), and ABOVE the trigger
             steps (softer muon >= 8 GeV, harder >= 13 GeV): the J/psi selection of 2026-11-28.
  rows       (eta+, phi+, eta-, phi-) of the reconstructed directions, 8 x 12 x 8 x 12 bins.
  window     smooth, s(m) = sigmoid((m - lo)/tau) sigmoid((hi - m)/tau).
             window 0 (adopted): lo, hi = 2.95, 3.25 -- the frozen J/psi window; tau = 3.75 MeV, the same fraction of
                       the half-width as for Z (0.25 GeV of 10 GeV).
             window 1 (control): 3.00 to 3.20, tau = 2.5 MeV: less background (the window holds 9 to 26 percent of
                       it per cell at +-150 MeV) and less tail.
  statistic  the s-weighted mean mass of the row; ten folds by event (event_id mod 10).
No background is subtracted in this first version: a row's mean is the mixture's.  With one free offset per
(eta+, eta-, delta-phi) group only the phi-dependence of the background share can leak into the fields.
Per window, fold and row: sum s, s x, s x^2, s^2, s^2 x, s^2 x^2  (x = m - 3.0969).

Known answer KDJ1 (written before the run): with a hard window 2.95-3.25 and restricted to the eight onia cells
above the steps (2, 3, 7, 8, 12, 13, 17, 18), the count of pairs is 1,961,029 (the data-stage configuration table,
probes/2026-11-29_fit_library/kstage.json).
usage: python -B nj_data.py -> nj_data_J.npz, nj_data.json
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
M0 = 3.0969
WINDOWS = ((2.95, 3.25, 0.00375), (3.00, 3.20, 0.0025))
STEP_LO, STEP_HI = 8.0, 13.0
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)


def soft(m, lo, hi, tau):
    return 1.0 / ((1.0 + np.exp(-(m - lo) / tau)) * (1.0 + np.exp(-(hi - m) / tau)))


def main():
    from otus_fastsim.anchors import cells as grid
    t0 = time.time()
    out = np.zeros((len(WINDOWS), NF, NBIN, 6))
    n_hard = 0
    for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1", "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            keep = (np.asarray(d["nMuon"]) == 2) & (m >= 2.85) & (m < 3.35)
            v = {k: np.asarray(d[k])[keep].astype(np.float64) for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1")}
            ev = np.asarray(d["event_id"])[keep]
            m = m[keep]
        acc = ((v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4)
               & (np.minimum(v["pt1"], v["pt2"]) >= STEP_LO) & (np.maximum(v["pt1"], v["pt2"]) >= STEP_HI))
        v, m, ev = {k: y[acc] for k, y in v.items()}, m[acc], ev[acc]
        cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
        n_hard += int((np.isin(cell, CELLS) & (m >= 2.95) & (m < 3.25)).sum())
        ie = lambda e: np.clip(np.floor((e + 2.4) / 0.6).astype(np.int64), 0, NE - 1)
        jb = lambda f: np.clip(np.floor((f + np.pi) / (np.pi / 6.0)).astype(np.int64), 0, NP - 1)
        pos1 = v["q1"] > 0
        iep, ien = np.where(pos1, ie(v["eta1"]), ie(v["eta2"])), np.where(pos1, ie(v["eta2"]), ie(v["eta1"]))
        jp, jn = np.where(pos1, jb(v["phi1"]), jb(v["phi2"])), np.where(pos1, jb(v["phi2"]), jb(v["phi1"]))
        idx = (ev % NF) * NBIN + ((iep * NP + jp) * NE + ien) * NP + jn
        x = m - M0
        for wi, (lo, hi, tau) in enumerate(WINDOWS):
            s = soft(m, lo, hi, tau)
            for a, w in enumerate((s, s * x, s * x * x, s * s, s * s * x, s * s * x * x)):
                out[wi, :, :, a] += np.bincount(idx, weights=w, minlength=NF * NBIN).reshape(NF, NBIN)
    tot = out.sum(axis=1)
    rep = {"KDJ1_count": n_hard, "KDJ1_expected": 1961029, "KDJ1_pass": bool(n_hard == 1961029), "windows": []}
    for wi, (lo, hi, tau) in enumerate(WINDOWS):
        s0 = tot[wi, :, 0]
        rows = int((s0 >= 100).sum())
        rep["windows"].append({"lo": lo, "hi": hi, "tau": tau, "sum_s": float(s0.sum()), "rows_ge_100": rows,
                               "share_of_pairs_in_those_rows": float(s0[s0 >= 100].sum() / s0.sum()), "median_pairs_per_row": float(np.median(s0[s0 >= 100]))})
        print("window %.2f-%.2f (tau %.2f MeV): sum s %.0f ; rows with 100 pairs %d holding %.1f%% of them, median %d pairs per row"
              % (lo, hi, 1e3 * tau, s0.sum(), rows, 100 * rep["windows"][-1]["share_of_pairs_in_those_rows"], rep["windows"][-1]["median_pairs_per_row"]))
    print("KDJ1: hard window 2.95-3.25 inside the eight cells above the steps: %d pairs (expected 1,961,029) -> %s ; %.0f s" % (n_hard, rep["KDJ1_pass"], time.time() - t0))
    np.savez(os.path.join(HERE, "nj_data_J.npz"), sums=out, windows=np.array(WINDOWS), m0=M0)
    json.dump(rep, open(os.path.join(HERE, "nj_data.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
