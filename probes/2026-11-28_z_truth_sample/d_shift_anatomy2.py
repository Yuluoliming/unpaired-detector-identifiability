# -*- coding: utf-8 -*-
"""Probe (numbers not to be quoted): generator level only, after d_shift_anatomy.py with the charge read
correctly.  What is left there: the mean Q = 1/pT(+) - 1/pT(-) of the two mixed classes differs a lot between
the samples (new +9.4 and -6.5, old -0.7 and +2.0, in 1e-4 per GeV).

In a mixed class Q splits into
    S = <1/pT(barrel muon) - 1/pT(endcap muon)>   (no charge in it; a scale difference a_g0 - a_g1 looks like it)
    A = the part that changes sign with the charge (d_g0 + d_g1 looks like it).
From the two classes:  S = (Q_be - Q_eb) / 2,  A = (Q_be + Q_eb) / 2.

Questions: is the difference in S a matter of soft muons (the old pool is the generator level of reconstructed
full-simulation events and may carry a pT threshold; the new sample keeps muons from 3.5 GeV)?  How large is
the difference in A, in the errors of the old pool?

Written before looking (2026-11-28, 04:30):
 S1  the softest muon of the old pool's selected pairs is above 15 GeV; of the new sample it is near 3.5 GeV.
     Probability 0.6.
 S2  with both muons above 25 GeV in both samples, S of the two samples agrees within 1.0e-4 per GeV.
     Probability 0.5.
 S3  A, bb and ee (the three readings d is taken from) differ between the samples by less than 3 errors each,
     with or without the cut.  Probability 0.5.

usage: python -B d_shift_anatomy2.py
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
from otus_fastsim.anchors import cells as grid  # noqa: E402

CELLS = (4, 8, 9, 13, 14, 19)
MMU = 0.1056583745


def table(pt, eta, phi, q, n):
    pos1 = q[:n] > 0
    pick = lambda x, plus: np.where(pos1 == plus, x[:n], x[n:])
    ptp, etap, ptm, etam = pick(pt, True), pick(eta, True), pick(pt, False), pick(eta, False)
    p = pt * np.cosh(eta)
    e = np.sqrt(p * p + MMU * MMU)
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    s = lambda x: x[:n] + x[n:]
    mass = np.sqrt(np.clip(s(e) ** 2 - s(px) ** 2 - s(py) ** 2 - s(pz) ** 2, 0, None))
    cell = np.asarray(grid.assign(pt[:n], eta[:n], pt[n:], eta[n:])["cell"])
    sel = np.isin(cell, CELLS) & (mass >= 81.0) & (mass < 101.0)
    return {"ptp": ptp[sel], "ptm": ptm[sel], "cls": (2 * (np.abs(etap) >= 1.2) + (np.abs(etam) >= 1.2))[sel], "qt": np.hypot(s(px), s(py))[sel],
            "cell": cell[sel]}


def readings(t, cut):
    k = np.minimum(t["ptp"], t["ptm"]) >= cut
    q = 1.0 / t["ptp"] - 1.0 / t["ptm"]
    out = {"pairs": int(k.sum())}
    m = {}
    for c in range(4):
        x = q[k & (t["cls"] == c)]
        m[c] = (x.mean(), x.std(ddof=1) / np.sqrt(x.size))
    out["bb"], out["ee"] = [1e4 * v for v in m[0]], [1e4 * v for v in m[3]]
    er = 0.5 * np.hypot(m[1][1], m[2][1])
    out["S"], out["A"] = [1e4 * 0.5 * (m[1][0] - m[2][0]), 1e4 * er], [1e4 * 0.5 * (m[1][0] + m[2][0]), 1e4 * er]
    return out


def main():
    z = np.load(os.path.join(ROOT, "studies", "G3-r", "parts", "pool_Z.npz"))
    n = int(z["n"])
    old = table(z["gpt"].astype(np.float64), z["eta"].astype(np.float64), z["phi"].astype(np.float64), z["q"], n)
    files = sorted(glob.glob("D:/otus_program_data/ZTG1/part_*.bin"))[:24]
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 16) for p in files]).astype(np.float64)
    cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
    new = table(cat(3, 7), cat(4, 8), cat(5, 9), -cat(6, 10), a.shape[0])       # the column is minus the charge
    res = {"softer_muon_pt_quantiles_0_0.001_0.01_0.1_0.5": {}, "readings_1e4_per_GeV": {}}
    for name, t in (("old_pool", old), ("new", new)):
        lo = np.minimum(t["ptp"], t["ptm"])
        qs = [float(lo.min())] + [float(v) for v in np.quantile(lo, [0.001, 0.01, 0.1, 0.5])]
        res["softer_muon_pt_quantiles_0_0.001_0.01_0.1_0.5"][name] = qs
        print("%-9s selected pairs %8d ; softer muon pT: min %.2f, 0.1%% %.2f, 1%% %.2f, 10%% %.2f, median %.2f ; mean pair pT %.2f" % (
            name, lo.size, *qs, t["qt"].mean()))
    print("\n%-6s %-9s %9s | %15s %15s %15s %15s" % ("cut", "sample", "pairs", "S (b - e)", "A (charge)", "bb", "ee"))
    for cut in (0.0, 10.0, 20.0, 25.0, 30.0):
        row = {}
        for name, t in (("old_pool", old), ("new", new)):
            r = readings(t, cut)
            row[name] = r
            print("%-6g %-9s %9d | " % (cut, name, r["pairs"]) + " ".join("%+7.3f ± %5.3f" % tuple(r[k]) for k in ("S", "A", "bb", "ee")))
        d = {k: [row["new"][k][0] - row["old_pool"][k][0], float(np.hypot(row["new"][k][1], row["old_pool"][k][1]))] for k in ("S", "A", "bb", "ee")}
        row["new_minus_old"] = d
        print("%-6g %-9s %9s | " % (cut, "new - old", "") + " ".join("%+7.3f ± %5.3f" % tuple(d[k]) for k in ("S", "A", "bb", "ee")))
        res["readings_1e4_per_GeV"]["softer_muon_above_%g" % cut] = row
    with open(os.path.join(HERE, "d_shift_anatomy2.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
