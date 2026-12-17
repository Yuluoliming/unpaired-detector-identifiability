# -*- coding: utf-8 -*-
"""Data-side inputs for "where does a power above 1 come from" (probe, sandbox; CPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

Ziqing 2026-12-03: "what is the difference between p = 1 and letting the data fix it; can we find the source".
The rows of the network route (nc_data.py, nj_data.py) are means of ALL opposite-sign pairs in a mass window, and the
model has signal only.  A background pair's mass does not follow the detector's shift the way the peak does (its
spectrum is smooth, so the window mean of the background stays where it is), so a share f of background in a row
makes the row's phi-modulation smaller by (1 - f).  If f is larger where the muons are softer, the modulation grows
faster with pT than the model says: a power above 1 without any pT dependence of the detector.
This script measures the share per row, with the selections of nc_data.py and nj_data.py:
  Z      same-sign pairs in the same smooth window (81-101, tau 0.25).  A same-sign pair has no "positive muon":
         it is entered with weight 1/2 in each of the two assignments.  share = k x SS / OS, k from the background
         layer of 2026-11-29 (1.27 to 1.61 in the five Z cells; 1.5 used, 1.0 and 2.0 as the range).
  J/psi  opposite-sign pairs in the two hard side bands 2.70-2.90 and 3.30-3.50 (the control bands of the fit
         library), above the trigger steps.  share = 0.75 x (N_lo + N_hi) / (sum s in 2.95-3.25): a straight line
         through the two bands; the bands lie symmetric about the window, and 0.30 / 0.40 is the ratio of widths.
         Known weakness (2026-11-28): signal leaking into the bands is not removed, so this share is high by
         7 to 23 percent of itself.
Also kept, for a check of the kinematics: sum s pT+ and sum s pT- of the opposite-sign pairs per row.

Known answers (written before the run):
  KS1  Z: sum s of the opposite-sign pairs equals nc_data.json's 4,800,089.889 to 1e-9 relative.
  KS2  J/psi: sum s per row equals nj_data_J.npz's window 0, all folds, to 1e-9 relative of the total.
usage: python -B ps_data.py -> ps_data.npz, ps_data.json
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
sys.stdout.reconfigure(encoding="utf-8")

NE, NP = 8, 12
NBIN = NE * NP * NE * NP
DS = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets")
COLS = ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1")


def soft(m, lo, hi, tau):
    return 1.0 / ((1.0 + np.exp(-(m - lo) / tau)) * (1.0 + np.exp(-(hi - m) / tau)))


def ie(e):
    return np.clip(np.floor((e + 2.4) / 0.6).astype(np.int64), 0, NE - 1)


def jb(f):
    return np.clip(np.floor((f + np.pi) / (np.pi / 6.0)).astype(np.int64), 0, NP - 1)


def row_of(e_p, f_p, e_n, f_n):
    return ((ie(e_p) * NP + jb(f_p)) * NE + ie(e_n)) * NP + jb(f_n)


def parts(name, lo, hi, steps):
    """Pairs of a data set with exactly two muons, in acceptance, mass in [lo, hi); optionally above the steps."""
    for p in sorted(glob.glob(os.path.join(DS, name, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            keep = (np.asarray(d["nMuon"]) == 2) & (m >= lo) & (m < hi)
            v = {k: np.asarray(d[k])[keep].astype(np.float64) for k in COLS}
            m = m[keep]
        acc = (v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4)
        if steps:
            acc &= (np.minimum(v["pt1"], v["pt2"]) >= 8.0) & (np.maximum(v["pt1"], v["pt2"]) >= 13.0)
        yield {k: y[acc] for k, y in v.items()}, m[acc]


def os_rows(v):
    pos1 = v["q1"] > 0
    pick = lambda a, b: (np.where(pos1, v[a], v[b]), np.where(pos1, v[b], v[a]))
    (ep, en), (fp, fn), (pp, pn) = pick("eta1", "eta2"), pick("phi1", "phi2"), pick("pt1", "pt2")
    return row_of(ep, fp, en, fn), pp, pn


def add(out, idx, w):
    out += np.bincount(idx, weights=w, minlength=NBIN)


def main():
    t0 = time.time()
    z_os, z_ss = np.zeros((3, NBIN)), np.zeros(NBIN)
    j_os, j_lo, j_hi, j_ss = np.zeros((3, NBIN)), np.zeros(NBIN), np.zeros(NBIN), np.zeros(NBIN)
    # ---- Z
    for v, m in parts("dimuon_pairs_v1", 77.0, 105.0, False):
        idx, pp, pn = os_rows(v)
        s = soft(m, 81.0, 101.0, 0.25)
        for a, w in enumerate((s, s * pp, s * pn)):
            add(z_os[a], idx, w)
    for v, m in parts("dimuon_pairs_ss_v1", 77.0, 105.0, False):
        s = 0.5 * soft(m, 81.0, 101.0, 0.25)
        add(z_ss, row_of(v["eta1"], v["phi1"], v["eta2"], v["phi2"]), s)
        add(z_ss, row_of(v["eta2"], v["phi2"], v["eta1"], v["phi1"]), s)
    # ---- J/psi
    for v, m in parts("dimuon_pairs_v1", 2.70, 3.50, True):
        idx, pp, pn = os_rows(v)
        s = soft(m, 2.95, 3.25, 0.00375)
        for a, w in enumerate((s, s * pp, s * pn)):
            add(j_os[a], idx, w)
        add(j_lo, idx, (m < 2.90).astype(float))
        add(j_hi, idx, (m >= 3.30).astype(float))
    for v, m in parts("dimuon_pairs_ss_v1", 2.85, 3.35, True):
        s = 0.5 * soft(m, 2.95, 3.25, 0.00375)
        add(j_ss, row_of(v["eta1"], v["phi1"], v["eta2"], v["phi2"]), s)
        add(j_ss, row_of(v["eta2"], v["phi2"], v["eta1"], v["phi1"]), s)
    ref_z = json.load(open(os.path.join(PROBES, "2026-12-03_network_chain", "nc_data.json"), encoding="utf-8"))["sum_s"]
    ref_j = np.load(os.path.join(PROBES, "2026-12-03_network_joint", "nj_data_J.npz"))["sums"][0].sum(axis=0)[:, 0]
    ks1 = abs(z_os[0].sum() - ref_z) / ref_z
    ks2 = float(np.abs(j_os[0] - ref_j).max() / ref_j.sum())
    rep = {"label": "probe, sandbox", "KS1_relative": ks1, "KS1_pass": bool(ks1 < 1e-9), "KS2_relative": ks2, "KS2_pass": bool(ks2 < 1e-9),
           "Z": {"sum_s_OS": float(z_os[0].sum()), "sum_s_SS": float(z_ss.sum()), "SS_over_OS": float(z_ss.sum() / z_os[0].sum())},
           "J": {"sum_s_OS": float(j_os[0].sum()), "side_lo": float(j_lo.sum()), "side_hi": float(j_hi.sum()),
                 "line_share": float(0.75 * (j_lo.sum() + j_hi.sum()) / j_os[0].sum()), "sum_s_SS": float(j_ss.sum()),
                 "SS_over_OS": float(j_ss.sum() / j_os[0].sum())}, "wall_s": time.time() - t0}
    print("KS1 %.2e -> %s ; KS2 %.2e -> %s" % (ks1, rep["KS1_pass"], ks2, rep["KS2_pass"]))
    print("Z: OS %.0f, SS %.0f, SS/OS %.4f" % (z_os[0].sum(), z_ss.sum(), rep["Z"]["SS_over_OS"]))
    print("J/psi: OS in the window %.0f ; side bands %.0f + %.0f ; straight-line share %.4f ; SS/OS %.4f ; %.0f s"
          % (j_os[0].sum(), j_lo.sum(), j_hi.sum(), rep["J"]["line_share"], rep["J"]["SS_over_OS"], time.time() - t0))
    np.savez(os.path.join(HERE, "ps_data.npz"), z_os=z_os, z_ss=z_ss, j_os=j_os, j_lo=j_lo, j_hi=j_hi, j_ss=j_ss)
    json.dump(rep, open(os.path.join(HERE, "ps_data.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
