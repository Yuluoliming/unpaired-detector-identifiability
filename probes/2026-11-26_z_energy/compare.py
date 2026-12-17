# -*- coding: utf-8 -*-
"""Probe (not a formal run; numbers not quotable).  The earlier Pythia Z sample (z_fsr_v2, used by FND2b for
the "generator difference" of the Z truth) was generated at Pythia's default 14 TeV.  Same generator source and
settings at 14 TeV and at 8 TeV: does the mean dimuon mass in the window 81 to 101 GeV move?

Selection as FND2b's group B: muons after radiation, pT > 3.5, |eta| < 2.4, the six Z cells of the anchor grid.

Expected, written before the first look (second thought, still before any output existed): the parton
luminosity falls faster with mass at the lower energy, so the mean mass in the window at 8 TeV is LOWER than
at 14 TeV, by 0 to 20 MeV (slope difference about 0.002 per GeV times a variance of about 4 GeV^2).  FND2b
found the 14 TeV Pythia sample 26 MeV below the 8 TeV sample 12353; so the energy would not explain that
difference, it would make the equal-energy difference larger.  The mean pair pT at 8 TeV is 10 to 20 per cent
lower.  (A first note here guessed the opposite sign; it was wrong reasoning and is replaced.)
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
COLS = None


def load(pattern):
    global COLS
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, pattern))):
        with open(p, encoding="ascii") as f:
            head = f.readline().strip().split(",")
        COLS = head
        rows.append(np.genfromtxt(p, delimiter=",", skip_header=1, usecols=range(1, len(head))))
    a = np.concatenate(rows)
    return {c: a[:, i] for i, c in enumerate(COLS[1:])}


def four(m, pt, y, phi):
    mt = np.hypot(m, pt)
    return mt * np.cosh(y), pt * np.cos(phi), pt * np.sin(phi), mt * np.sinh(y)


def stats(v):
    a = four(v["a1_m"], v["a1_pt"], v["a1_y"], v["a1_phi"])
    b = four(v["a2_m"], v["a2_pt"], v["a2_y"], v["a2_phi"])
    e, px, py, pz = (a[i] + b[i] for i in range(4))
    mass = np.sqrt(np.clip(e * e - px * px - py * py - pz * pz, 0, None))
    ptll, yll = np.hypot(px, py), 0.5 * np.log((e + pz) / (e - pz))
    eta = [np.arcsinh(x[3] / np.hypot(x[1], x[2])) for x in (a, b)]
    cell = np.asarray(grid.assign(v["a1_pt"], eta[0], v["a2_pt"], eta[1])["cell"])
    sel = np.isin(cell, CELLS) & (mass >= 81.0) & (mass < 101.0)
    m = mass[sel]
    out = {"events": int(mass.size), "in_cells_and_window": int(sel.sum()), "mean_mass": float(m.mean()), "err": float(m.std(ddof=1) / np.sqrt(m.size)),
           "sd_mass": float(m.std(ddof=1)), "mean_pair_pt": float(ptll[sel].mean()), "mean_abs_y": float(np.abs(yll[sel]).mean()),
           "mean_boson_mass_all": float(v["onia_m"].mean()), "per_cell": {}}
    for c in CELLS:
        k = sel & (cell == c)
        out["per_cell"][str(c)] = [float(mass[k].mean()), float(mass[k].std(ddof=1) / np.sqrt(k.sum())), int(k.sum())]
    return out


def main():
    res = {"14": stats(load("z_14tev_*.csv")), "8": stats(load("z_8tev_*.csv"))}
    d = res["8"]["mean_mass"] - res["14"]["mean_mass"]
    e = float(np.hypot(res["8"]["err"], res["14"]["err"]))
    res["mean_mass_8_minus_14_GeV"], res["err"] = d, e
    res["fnd2b_for_comparison"] = {"pythia_sample_minus_12353_GeV": -0.025841, "err": 0.008438, "pythia_sample_mean": 90.919362,
                                   "generator_pairs_of_12353_mean": 90.945202}
    json.dump(res, open(os.path.join(HERE, "compare.json"), "w", encoding="utf-8"), indent=1)
    for k in ("14", "8"):
        r = res[k]
        print("%2s TeV: %d events, %d in the six cells and the window; mean mass %.4f +- %.4f; sd %.3f; mean pair pT %.2f; mean |y| %.3f"
              % (k, r["events"], r["in_cells_and_window"], r["mean_mass"], r["err"], r["sd_mass"], r["mean_pair_pt"], r["mean_abs_y"]))
    print("8 TeV minus 14 TeV: %+.1f +- %.1f MeV   (FND2b: Pythia sample minus 12353: -25.8 +- 8.4 MeV)" % (1000 * d, 1000 * e))
    print("per cell, 8 minus 14 (MeV):", "  ".join("%s: %+.0f +- %.0f" % (c, 1000 * (res["8"]["per_cell"][str(c)][0] - res["14"]["per_cell"][str(c)][0]),
                                                 1000 * np.hypot(res["8"]["per_cell"][str(c)][1], res["14"]["per_cell"][str(c)][1])) for c in CELLS))


if __name__ == "__main__":
    main()
