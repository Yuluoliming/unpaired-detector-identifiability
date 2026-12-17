# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): does leaving out multiparton interactions and hadronisation
change the muon pair of the PYTHIA Z sample?

Reference: the 8 TeV sample of the probe of 2026-11-26 (all PYTHIA defaults, 400,000 events, 1,499 s per 200,000
events).  New: the same generator source and settings plus PartonLevel:MPI = off and HadronLevel:all = off
(2,000,000 events, 46 s per 250,000 events).  Selection as that probe: muons after radiation in the six Z cells,
pair mass 81 to 101 GeV.

Written before looking (2026-11-28, 01:55):
 F1  at least 15 times faster per event.  (Seen before this script: 41 times.)
 F2  mean mass in the window, fast minus default: within 20 MeV in absolute value.  Probability 0.8.
 F3  mean pair pT of the selected pairs differs by less than 10%.  Probability 0.7.
 F4  share of selected pairs with a photon radiated in the decay differs by less than 0.01.  Probability 0.8.

usage: python -B compare_fast.py <folder with zfast_*.csv>
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-26_z_energy"))
import compare as C  # noqa: E402

NEED = ("onia_m", "a1_m", "a1_pt", "a1_y", "a1_phi", "a2_m", "a2_pt", "a2_y", "a2_phi", "ng1", "ng2")


def load(pattern):
    rows = []
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="ascii") as f:
            head = f.readline().strip().split(",")
        rows.append(np.loadtxt(p, delimiter=",", skiprows=1, usecols=[head.index(c) for c in NEED]))
    a = np.concatenate(rows)
    return {c: a[:, i] for i, c in enumerate(NEED)}


def more(v):
    a = C.four(v["a1_m"], v["a1_pt"], v["a1_y"], v["a1_phi"])
    b = C.four(v["a2_m"], v["a2_pt"], v["a2_y"], v["a2_phi"])
    e, px, py, pz = (a[i] + b[i] for i in range(4))
    mass = np.sqrt(np.clip(e * e - px * px - py * py - pz * pz, 0, None))
    eta = [np.arcsinh(x[3] / np.hypot(x[1], x[2])) for x in (a, b)]
    cell = np.asarray(C.grid.assign(v["a1_pt"], eta[0], v["a2_pt"], eta[1])["cell"])
    sel = np.isin(cell, C.CELLS) & (mass >= 81.0) & (mass < 101.0)
    ph = (v["ng1"] + v["ng2"]) > 0
    pt = np.hypot(px, py)[sel]
    return {"share_with_a_decay_photon": float(ph[sel].mean()), "share_selected": float(sel.mean()),
            "share_of_selected_below_86": float((mass[sel] < 86.0).mean()),
            "pair_pt_quantiles_25_50_75_90": [float(x) for x in np.quantile(pt, [0.25, 0.5, 0.75, 0.9])]}


def main():
    res = {}
    for name, pattern in (("default_2026-11-26", os.path.join(ROOT, "probes", "2026-11-26_z_energy", "z_8tev_*.csv")),
                          ("fast", os.path.join(sys.argv[1], "zfast_*.csv"))):
        v = load(pattern)
        s = C.stats(v)
        s.update(more(v))
        res[name] = s
        print(name, json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in s.items() if k != "per_cell"}))
        print("   per cell:", {k: [round(x[0], 4), round(x[1], 4)] for k, x in s["per_cell"].items()})
    a, b = res["fast"], res["default_2026-11-26"]
    res["fast_minus_default"] = {"mean_mass_MeV": [round(1000 * (a["mean_mass"] - b["mean_mass"]), 2), round(1000 * float(np.hypot(a["err"], b["err"])), 2)],
                                 "mean_pair_pt_ratio": round(a["mean_pair_pt"] / b["mean_pair_pt"], 4),
                                 "share_with_a_decay_photon": round(a["share_with_a_decay_photon"] - b["share_with_a_decay_photon"], 5),
                                 "share_selected": round(a["share_selected"] - b["share_selected"], 5),
                                 "per_cell_mean_mass_MeV": {k: [round(1000 * (a["per_cell"][k][0] - b["per_cell"][k][0]), 1),
                                                                round(1000 * float(np.hypot(a["per_cell"][k][1], b["per_cell"][k][1])), 1)] for k in a["per_cell"]}}
    print("fast minus default:", json.dumps(res["fast_minus_default"]))
    with open(os.path.join(HERE, "compare_fast.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
