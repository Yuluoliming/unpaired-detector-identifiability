# -*- coding: utf-8 -*-
"""How far is the smooth window's statistic from the hard window's, on the data?  (probe; CPU)

The network route replaces the frozen hard window [81, 101) by s(m) = sigmoid((m - 81)/tau) sigmoid((101 - m)/tau).
Ziqing 2026-12-03: the route may define its own statistics, "但是要给足理由".  One part of the reason is that the
change is small where it does not matter: this script measures, row by row on the data (same pairs, same rows),
    mean mass with the smooth window  minus  mean mass with the hard window,
in MeV and in units of the row's error, for tau = 0.25 GeV (adopted) and, as controls, 0.1 and 0.5 GeV.

Written before the run (2026-12-03; probability):
  H1 (0.7)  tau = 0.25: the difference is below 0.1 row errors in every row with at least 100 pairs, and its mean over
            the rows is below 2 MeV in absolute value.
  H2 (0.7)  the share of the statistic's weight carried by pairs within 2 tau of an edge is below 3 percent.
usage: python -B nc_soft_vs_hard.py -> nc_soft_vs_hard.json
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.stdout.reconfigure(encoding="utf-8")
NE, NP = 8, 12
NBIN = NE * NP * NE * NP
M0, LO, HI = 91.1876, 81.0, 101.0
TAUS = (0.1, 0.25, 0.5)


def main():
    S = {t: np.zeros((NBIN, 4)) for t in TAUS}          # sum s, s x, s^2, s^2 x^2 (about M0)
    Hd = np.zeros((NBIN, 3))                             # n, sum x, sum x^2
    edge = {t: 0.0 for t in TAUS}
    tot = {t: 0.0 for t in TAUS}
    for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1", "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            keep = (np.asarray(d["nMuon"]) == 2) & (m >= LO - 4.0) & (m < HI + 4.0)
            v = {k: np.asarray(d[k])[keep].astype(np.float64) for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1")}
            m = m[keep]
        acc = (v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4)
        v, m = {k: y[acc] for k, y in v.items()}, m[acc]
        ie = lambda e: np.clip(np.floor((e + 2.4) / 0.6).astype(np.int64), 0, NE - 1)
        jb = lambda f: np.clip(np.floor((f + np.pi) / (np.pi / 6.0)).astype(np.int64), 0, NP - 1)
        pos1 = v["q1"] > 0
        iep, ien = np.where(pos1, ie(v["eta1"]), ie(v["eta2"])), np.where(pos1, ie(v["eta2"]), ie(v["eta1"]))
        jp, jn = np.where(pos1, jb(v["phi1"]), jb(v["phi2"])), np.where(pos1, jb(v["phi2"]), jb(v["phi1"]))
        idx = ((iep * NP + jp) * NE + ien) * NP + jn
        x = m - M0
        hard = (m >= LO) & (m < HI)
        for a, w in enumerate((hard.astype(float), hard * x, hard * x * x)):
            Hd[:, a] += np.bincount(idx, weights=w, minlength=NBIN)
        for t in TAUS:
            s = 1.0 / ((1.0 + np.exp(-(m - LO) / t)) * (1.0 + np.exp(-(HI - m) / t)))
            for a, w in enumerate((s, s * x, s * s, s * s * x * x)):
                S[t][:, a] += np.bincount(idx, weights=w, minlength=NBIN)
            near = (np.abs(m - LO) < 2 * t) | (np.abs(m - HI) < 2 * t)
            edge[t] += float(s[near].sum())
            tot[t] += float(s.sum())
    ok = Hd[:, 0] >= 100
    mh = Hd[ok, 1] / Hd[ok, 0]
    eh = np.sqrt((Hd[ok, 2] / Hd[ok, 0] - mh ** 2) / Hd[ok, 0])
    out = {"n_rows": int(ok.sum()), "hard_pairs": float(Hd[:, 0].sum()), "taus": {}}
    for t in TAUS:
        ms = S[t][ok, 1] / S[t][ok, 0]
        d = ms - mh
        out["taus"][str(t)] = {"sum_s": float(S[t][:, 0].sum()), "mean_diff_MeV": float(1e3 * d.mean()), "rms_diff_MeV": float(1e3 * d.std()),
                               "max_abs_diff_in_row_errors": float(np.max(np.abs(d) / eh)), "rms_diff_in_row_errors": float(np.sqrt(np.mean((d / eh) ** 2))),
                               "weight_share_within_2tau_of_an_edge": edge[t] / tot[t]}
        r = out["taus"][str(t)]
        print("tau %.2f GeV: sum s %.0f (hard count %.0f) ; soft minus hard row mean: mean %+.2f MeV, rms %.2f MeV, largest %.3f row errors (rms %.3f) ; weight within 2 tau of an edge %.2f%%"
              % (t, r["sum_s"], out["hard_pairs"], r["mean_diff_MeV"], r["rms_diff_MeV"], r["max_abs_diff_in_row_errors"], r["rms_diff_in_row_errors"], 100 * r["weight_share_within_2tau_of_an_edge"]))
    a = out["taus"]["0.25"]
    out["tests"] = {"H1": bool(a["max_abs_diff_in_row_errors"] < 0.1 and abs(a["mean_diff_MeV"]) < 2.0), "H2": bool(a["weight_share_within_2tau_of_an_edge"] < 0.03)}
    print(out["tests"])
    json.dump(out, open(os.path.join(HERE, "nc_soft_vs_hard.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
