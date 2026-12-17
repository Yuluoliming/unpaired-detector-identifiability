# -*- coding: utf-8 -*-
"""Probe (numbers not to be quoted): the new Z truth sample (ZTG1, PYTHIA 8 alone) against the generator-level
muons of the full simulation (the pool of G3-r, built from record 12353, MadGraph + PYTHIA 6).

Both at generator level, muons after radiation, same selection: the six Z cells, pair mass 81 to 101 GeV.
The pool has no boson mass, so the peak is taken from the pair mass after radiation ("balance point": the centre
with as many pairs within 1.5 GeV below as above).

Why: on 2026-11-28 MadGraph's default model and PYTHIA 8 were found 31 +- 5 MeV apart in the Z peak before
radiation, the size of the two width conventions.  That the full simulation carries the fixed-width convention
was an inference; this compares the two samples directly.

Written before looking (2026-11-28, 02:55):
 Z1  balance point, full simulation minus ZTG1: between +25 and +45 MeV.  Probability 0.7.
 Z2  mean mass in the window, full simulation minus ZTG1: between +20 and +50 MeV.  Probability 0.7.
 Z3  mean pair pT of the selected pairs differs by less than 15%.  Probability 0.6.
 Z4  the share of selected pairs below 86 GeV (the radiative tail) differs by less than 0.01.  Probability 0.6.

usage: python -B compare_with_fullsim_truth.py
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


def balance(m, w=1.5, lo=90.0, hi=92.4):
    m = np.sort(m)
    f = lambda c: (np.searchsorted(m, c) - np.searchsorted(m, c - w)) - (np.searchsorted(m, c + w) - np.searchsorted(m, c))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def readings(pt1, eta1, phi1, pt2, eta2, phi2, seed):
    def p4(pt, eta, phi):
        p = pt * np.cosh(eta)
        return np.sqrt(p * p + MMU * MMU), pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    a, b = p4(pt1, eta1, phi1), p4(pt2, eta2, phi2)
    e, px, py, pz = (a[i] + b[i] for i in range(4))
    mass = np.sqrt(np.clip(e * e - px * px - py * py - pz * pz, 0, None))
    cell = np.asarray(grid.assign(pt1, eta1, pt2, eta2)["cell"])
    sel = np.isin(cell, CELLS) & (mass >= 81.0) & (mass < 101.0)
    m, ptll = mass[sel], np.hypot(px, py)[sel]
    yll = 0.5 * np.log((e + pz) / (e - pz))[sel]
    near = m[(m >= 87.0) & (m < 95.5)]
    rng = np.random.default_rng(seed)
    k = max(near.size // 20, 1000)
    sub = [balance(near[rng.integers(0, near.size, k)]) for _ in range(20)]
    return {"pairs": int(m.size), "mean_mass_GeV": float(m.mean()), "mean_mass_error_GeV": float(m.std(ddof=1) / np.sqrt(m.size)),
            "balance_point_GeV": balance(near), "balance_point_error_GeV": float(np.std(sub, ddof=1) * np.sqrt(k / near.size)),
            "sd_mass_GeV": float(m.std(ddof=1)), "share_below_86": float((m < 86.0).mean()), "mean_pair_pt_GeV": float(ptll.mean()),
            "pair_pt_quantiles_25_50_75_90": [float(x) for x in np.quantile(ptll, [0.25, 0.5, 0.75, 0.9])], "mean_abs_y": float(np.abs(yll).mean()),
            "softer_muon_pt_median": float(np.median(np.minimum(pt1, pt2)[sel])), "harder_muon_pt_median": float(np.median(np.maximum(pt1, pt2)[sel]))}


def main():
    z = np.load(os.path.join(ROOT, "studies", "G3-r", "parts", "pool_Z.npz"))
    n = int(z["n"])
    g, eta, phi = z["gpt"].astype(np.float64), z["eta"].astype(np.float64), z["phi"].astype(np.float64)
    full = readings(g[:n], eta[:n], phi[:n], g[n:], eta[n:], phi[n:], 74120001)
    files = sorted(glob.glob("D:/otus_program_data/ZTG1/part_*.bin"))[:20]          # 20 of the 73 files are plenty here
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 16) for p in files]).astype(np.float64)
    new = readings(a[:, 3], a[:, 4], a[:, 5], a[:, 7], a[:, 8], a[:, 9], 74120002)
    res = {"full_simulation_generator_level": dict(full, pool_pairs=n), "ZTG1": dict(new, files_read=len(files))}
    d = lambda k: full[k] - new[k]
    res["full_simulation_minus_ZTG1"] = {
        "balance_point_MeV": [1000 * d("balance_point_GeV"), 1000 * float(np.hypot(full["balance_point_error_GeV"], new["balance_point_error_GeV"]))],
        "mean_mass_MeV": [1000 * d("mean_mass_GeV"), 1000 * float(np.hypot(full["mean_mass_error_GeV"], new["mean_mass_error_GeV"]))],
        "sd_mass_MeV": 1000 * d("sd_mass_GeV"), "share_below_86": d("share_below_86"), "mean_pair_pt_ratio": full["mean_pair_pt_GeV"] / new["mean_pair_pt_GeV"],
        "mean_abs_y": d("mean_abs_y")}
    for k, v in res.items():
        print(k, json.dumps({a_: (round(b_, 5) if isinstance(b_, float) else b_) for a_, b_ in v.items()}))
    with open(os.path.join(HERE, "compare_with_fullsim_truth.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
