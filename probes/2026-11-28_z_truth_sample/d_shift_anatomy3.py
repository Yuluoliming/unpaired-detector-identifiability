# -*- coding: utf-8 -*-
"""Probe (numbers not to be quoted): generator level only.  d_shift_anatomy2.py found that in the new sample
(PYTHIA 8 alone) the endcap muon of a barrel-endcap pair is harder than the barrel muon (S = +8.1e-4 per GeV),
while in the old pool (MadGraph + PYTHIA 6, generator level of the full simulation) it is not (S = -1.3e-4);
a pT threshold does not explain it (the softest muon is at 3.5 GeV in both).

A reading without classes or cells in it:
    R = (pT_f - pT_b) / (pT_f + pT_b),
f the muon that goes more along the pair (the larger eta * sign of the pair's rapidity), b the other.
R measures whether the muon on the pair's side is the harder one.  It is what the angular coefficient A1
(sin 2theta cos phi in the Collins-Soper frame) does to the two pT.  A parton shower and a matrix element with
extra jets are known to differ in these coefficients, and they vanish as the pair pT goes to zero.

Written before looking (2026-11-28, 04:28):
 T1  R of the new sample is above R of the old pool, and the difference grows with the pair pT: below 10 GeV it
     is less than a fifth of what it is between 40 and 80 GeV.  Probability 0.6.
 T2  the difference is there at every |y| (same sign in the three |y| ranges).  Probability 0.6.

usage: python -B d_shift_anatomy3.py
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
QT = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 1e9)
YB = (0.0, 0.8, 1.6, 2.4)


def table(pt, eta, phi, n):
    p = pt * np.cosh(eta)
    e = np.sqrt(p * p + MMU * MMU)
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    s = lambda x: x[:n] + x[n:]
    E, PZ = s(e), s(pz)
    mass = np.sqrt(np.clip(E ** 2 - s(px) ** 2 - s(py) ** 2 - PZ ** 2, 0, None))
    cell = np.asarray(grid.assign(pt[:n], eta[:n], pt[n:], eta[n:])["cell"])
    sel = np.isin(cell, CELLS) & (mass >= 81.0) & (mass < 101.0)
    first_fwd = (eta[:n] - eta[n:]) * np.sign(PZ) > 0
    ptf, ptb = np.where(first_fwd, pt[:n], pt[n:]), np.where(first_fwd, pt[n:], pt[:n])
    return {"R": ((ptf - ptb) / (ptf + ptb))[sel], "qt": np.hypot(s(px), s(py))[sel], "absy": np.abs(0.5 * np.log((E + PZ) / (E - PZ)))[sel]}


def main():
    z = np.load(os.path.join(ROOT, "studies", "G3-r", "parts", "pool_Z.npz"))
    n = int(z["n"])
    old = table(z["gpt"].astype(np.float64), z["eta"].astype(np.float64), z["phi"].astype(np.float64), n)
    files = sorted(glob.glob("D:/otus_program_data/ZTG1/part_*.bin"))[:24]
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 16) for p in files]).astype(np.float64)
    cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
    new = table(cat(3, 7), cat(4, 8), cat(5, 9), a.shape[0])
    res = {"by_pair_pt": [], "by_abs_y": []}
    mean = lambda x: (float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size)))

    def line(name, ko, kn):
        o, w = mean(old["R"][ko]), mean(new["R"][kn])
        row = {"range": name, "share_old": float(ko.mean()), "share_new": float(kn.mean()), "R_old": o, "R_new": w,
               "new_minus_old": [w[0] - o[0], float(np.hypot(o[1], w[1]))]}
        print("%-16s share %.3f / %.3f   R old %+.5f ± %.5f   R new %+.5f ± %.5f   new - old %+.5f ± %.5f" % (
            name, row["share_old"], row["share_new"], *o, *w, *row["new_minus_old"]))
        return row
    print("all selected pairs")
    res["all"] = line("all", np.ones(old["R"].size, bool), np.ones(new["R"].size, bool))
    print("by pair pT (GeV)")
    for lo, hi in zip(QT[:-1], QT[1:]):
        res["by_pair_pt"].append(line("%g to %g" % (lo, hi), (old["qt"] >= lo) & (old["qt"] < hi), (new["qt"] >= lo) & (new["qt"] < hi)))
    print("by |y| of the pair")
    for lo, hi in zip(YB[:-1], YB[1:]):
        res["by_abs_y"].append(line("%g to %g" % (lo, hi), (old["absy"] >= lo) & (old["absy"] < hi), (new["absy"] >= lo) & (new["absy"] < hi)))
    with open(os.path.join(HERE, "d_shift_anatomy3.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
