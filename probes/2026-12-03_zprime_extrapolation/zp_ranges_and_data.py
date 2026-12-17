# -*- coding: utf-8 -*-
"""Probe, sandbox (2026-12-03).  Two CPU-only readings for the Z-prime extrapolation probe; numbers are not results.

(1) The muon pT range the kernel b0s_contwidth was trained on.  Declared: D:/otus_program_data/otus_fastsim/artifacts/b0s_contwidth_v1.json
    ("3.5 <= pT < 200 GeV and |eta| < 2.4", grid pt_edges ends at 200).  Empirical: the training rows of
    D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1 (split == 0 (train), dR < 0.01 and pass_dxy == 1, the kernel's caliber
    and cut, n_used 11,200,845 in the artifact): the generator pT (the kernel's input) distribution, its maximum, and the
    pT above which fewer than 1000 training muons remain (1000 = the artifact's merge_rule.min_events).
(2) What data could check: opposite-sign pairs with exactly two muons (nMuon == 2) in
    D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-*.npz (both pT > 3.5, |eta| < 2.4, opposite sign by construction)
    with mass above 200, 400, 600, 1000 GeV.
Output: zp_ranges_and_data.json.   Run: python -B zp_ranges_and_data.py   (no arguments)
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SIM = os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\datasets", "sim12353_muons_v1")
PAIRS = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1")


def main():
    pts = []
    for p in sorted(glob.glob(os.path.join(SIM, "part-*.npz"))):
        z = np.load(p)
        ok = (z["split"] == 0) & (z["dR"] < 0.01) & (z["pass_dxy"] == 1)
        pts.append(z["gen_pt"][ok])
    pt = np.sort(np.concatenate(pts))
    n = pt.size
    out = {"n_train_rows_caliber": int(n), "artifact_n_used": 11200845, "declared_range_GeV": [3.5, 200.0],
           "gen_pt_max": float(pt[-1]), "gen_pt_quantiles": {str(q): float(np.quantile(pt, q)) for q in (0.5, 0.9, 0.99, 0.999, 0.9999)},
           "count_above": {str(t): int((pt > t).sum()) for t in (50, 100, 142.76, 200, 300, 500)},
           "pt_with_1000_muons_above": float(pt[-1000])}
    out["thresholds_for_outside"] = {"declared_200": 200.0, "empirical_max": out["gen_pt_max"], "thin_1000_above": out["pt_with_1000_muons_above"]}
    cnt = {str(t): 0 for t in (200, 400, 600, 1000)}
    tot, n2 = 0, 0
    for p in sorted(glob.glob(os.path.join(PAIRS, "part-*.npz"))):
        z = np.load(p)
        m, nm = z["m"], z["nMuon"]
        sel = (z["q1"] * z["q2"] < 0) & (z["pt1"] > 3.5) & (z["pt2"] > 3.5) & (np.abs(z["eta1"]) < 2.4) & (np.abs(z["eta2"]) < 2.4)
        tot += int(m.size)
        e = sel & (nm == 2)
        n2 += int(e.sum())
        for t in cnt:
            cnt[t] += int((e & (m > float(t))).sum())
    out["data_pairs"] = {"n_pairs_files": tot, "n_exactly_two_muons_os": n2, "mass_above_GeV": cnt}
    json.dump(out, open(os.path.join(HERE, "zp_ranges_and_data.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
