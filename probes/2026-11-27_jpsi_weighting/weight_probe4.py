# -*- coding: utf-8 -*-
"""Fourth step of the probe for the weighting of the new J/psi sample (sandbox numbers, not to be quoted).

The third step read the steps of the data: softer muon at 8.0 GeV, harder muon at 13.0 GeV, both sharp within one
bin (0.25 and 0.5 GeV).  A cut above them closes the two muons but empties the four cells of lowest pT and loses a
fifth of the data.  This step tries a way that keeps the three decided quantities, all the data and all twelve
cells: a fourth, discrete label "where the pair sits relative to the two steps":
   0  below a step   (softer < 7.75 or harder < 12.5)
   1  on a step      (not 0, and softer < 8.25 or harder < 13.5)
   2  above both     (softer >= 8.25 and harder >= 13.5)
Schemes:  R3 = S1 x this label;  R2 = S1 x (label 0 against labels 1 and 2 together).
Also: the cut exactly at the steps (softer >= 8.0, harder >= 13.0) with S1, for the share of data kept.

Written before looking (2026-11-27):
 H1  R3 closes both muons within 10 % in every bin holding over 1 % of the data, and keeps the occupancy of the
     twelve cells within 3 %.
 H2  R3 costs less than 10 % of the effective pairs of S1 (1.40 million).
 H3  the cut at 8.0 / 13.0 keeps between 85 % and 90 % of the data signal.

usage: python -B weight_probe4.py
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weight_probe as P1  # noqa: E402
import weight_probe2 as P2  # noqa: E402
import weight_probe3 as P3  # noqa: E402

q = P2.q


def label(d):
    below = (d["mu_lo"] < 7.75) | (d["mu_hi"] < 12.5)
    on = (~below) & ((d["mu_lo"] < 8.25) | (d["mu_hi"] < 13.5))
    return np.where(below, 0.0, np.where(on, 1.0, 2.0))


def main():
    D, S = P2.load_data(), P2.load_sample()
    for d in (D, S):
        d["region3"] = label(d)
        d["region2"] = np.minimum(d["region3"], 1.0)
        d["mu_lo_fine"], d["mu_hi_fine"] = d["mu_lo"], d["mu_hi"]
    P2.CHECK["mu_lo_fine"] = np.arange(6.0, 11.01, 0.25).tolist()
    P2.CHECK["mu_hi_fine"] = np.arange(10.0, 17.01, 0.5).tolist()
    res = {"share_of_data_signal_by_label": [q(D["w"][D["region3"] == k].sum() / D["w"].sum(), 4) for k in (0, 1, 2)],
           "share_of_sample_rows_by_label": [q(np.mean(S["region3"] == k), 4) for k in (0, 1, 2)], "runs": {}}
    print("share of the data signal below / on / above the steps:", res["share_of_data_signal_by_label"], " sample rows:", res["share_of_sample_rows_by_label"])
    R3 = P3.S1 + [("region3", [-0.5, 0.5, 1.5, 2.5])]
    R2 = P3.S1 + [("region2", [-0.5, 0.5, 1.5])]
    for name, scheme, cut in (("S1", P3.S1, (3.5, 3.5)), ("R2", R2, (3.5, 3.5)), ("R3", R3, (3.5, 3.5)), ("S1_cut_at_the_steps_8_and_13", P3.S1, (8.0, 13.0))):
        r = P3.run(D, S, scheme, cut)
        res["runs"][name] = r
        print("\n==", name, "==")
        print(json.dumps({k: v for k, v in r.items() if k != "closure_chi2_per_bin_and_largest_relative_difference"}, ensure_ascii=False))
        print("  closure (chi2/bin, largest rel. diff):", "; ".join("%s %s %s" % (k, v[0], v[1]) for k, v in r["closure_chi2_per_bin_and_largest_relative_difference"].items()))
    with open(os.path.join(HERE, "weight_probe4.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
