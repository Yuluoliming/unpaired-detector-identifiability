# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): known answer for the method that will fix the J/psi spectrum,
in a world that has the third trigger step at 17 GeV.

Method under test ("3b"): only pairs above the steps (softer muon >= 8.5, harder >= 13.5 GeV); efficiency =
e1(softer) x e2(harder), free bin by bin below the anchor (14, 20) and 1 above; spectrum before radiation = the
smooth curve per |y| bin.  This is what gave, on the data, an index of 5.5 at 30 GeV instead of 5.0.
It had no known answer with a 17 GeV step: the made-up triggers of attempts 1 to 3 had none.

Worlds (sample B plays the data, sample A is the model; truth "a" of the earlier attempts):
 P   the "or" of four trigger paths of step_table.py: (17, 8) at 0.92, (13, 8) at 0.80, single 17, single 8.
     Above the steps this is 0.81 for a harder muon below 17 GeV and 0.99 above.
 PB  as P, times 1.12 when the softer muon is also above 17 GeV (the data show +10 to +20% there).
For comparison the plateau method of attempt 2 with (10, 15), which treats everything above 15 GeV as flat.

Readings: fitted index against the truth; e2 below 17 GeV; mean mass in the window for the pairs above the steps
(softer >= 8, harder >= 13), after weighting to the pseudo-data, minus the same with the true spectrum.

Written before looking (2026-11-28, 02:45):
 I1  method 3b, both worlds: index at 30 GeV within 0.15 of the truth (4.47, 4.65, 4.92) and at 50 GeV within
     0.10 (5.42, 5.60, 5.87), in each |y| bin.
 I2  world P: fitted e2 in the bins between 13.5 and 17 GeV within 0.03 of 0.82 (the true 0.812 / 0.9895).
 I3  method 3b: mean mass, all pairs above the steps, within 0.005 MeV of the reference; every cell within 0.012.
 I4  attempt 2 with (10, 15) in world P: index at 30 GeV LOW by 0.2 to 0.7, and the mean mass (all pairs above
     the steps) off by -0.015 to -0.06 MeV.  This is the mistake found on the data, reproduced on purpose.

usage: python -B ka_17gev.py <folder with the .bin files of samples A and B>
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spectrum_fit as F  # noqa: E402
import spectrum_fit2 as G  # noqa: E402
import spectrum_fit3 as H  # noqa: E402
import step_table as T  # noqa: E402

q = F.q


def above(d, lo=8.0, hi=13.0):
    m = (d["mu_lo"] >= lo) & (d["mu_hi"] >= hi)
    return {k: x[m] for k, x in d.items()}, m


def main():
    folder = sys.argv[1]
    A, B = G.load_gun(folder, "A"), G.load_gun(folder, "B")
    bA, bB = F.base_weight(A["pt_pre"]), F.base_weight(B["pt_pre"])
    agg_all = H.aggregate(A, bA)
    keep_c = (H.E_LO[agg_all["ilo"]] >= 8.5 - 1e-9) & (H.E_HI[agg_all["ihi"]] >= 13.5 - 1e-9)
    agg = {k: v[keep_c] for k, v in agg_all.items()}
    A8, mA = above(A)
    bA8 = bA[mA]
    res = {}
    for world, boost in (("P", 0.0), ("PB", 0.12)):
        print("\n================ world %s ================" % world)
        eff = T.trigger_paths(B["mu_lo"], B["mu_hi"]) * (1.0 + boost * 0.5 * (1.0 + np.tanh((B["mu_lo"] - 17.0) / 0.12)))
        wb = bB * np.exp(F.lns_true(B["pt_pre"], B["absy_pre"])) * eff
        win = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
        D = {k: x[win] for k, x in B.items()}
        D["w"] = wb[win]
        D8, _ = above(D)
        print("  pseudo-data: share above the steps %.3f ; of those, harder muon below 17: %.3f" % (
            D8["w"].sum() / D["w"].sum(), D8["w"][D8["mu_hi"] < 17.0].sum() / D8["w"].sum()))
        step4 = F.Step4(D8, A8)
        w_ref, _ = step4(bA8 * np.exp(F.lns_true(A8["pt_pre"], A8["absy_pre"])))
        out = {}
        # method 3b
        keep = (D["mu_lo"] >= 8.5) & (D["mu_hi"] >= 13.5)
        r = H.fit(agg, H.data_hists(D, keep), 14.0, 20.0, delta=0.0)
        i30, i50 = r["par"][:, 1], r["par"][:, 1] + r["par"][:, 2] * np.log(50.0 / 30.0)
        e2 = r["e2"][r["free2"]]
        edges2 = H.E_HI[1:][r["free2"]]
        print(" method 3b: chi2 %.0f / %d ; index at 30: %s ; at 50: %s" % (r["chi2"], r["bins"] - r["parameters"], " ".join("%.2f" % x for x in i30), " ".join("%.2f" % x for x in i50)))
        print("    e2 by upper edge: " + " ".join("%g:%.3f" % (a, b) for a, b in zip(edges2, e2)))
        print("    e1 by upper edge: " + " ".join("%g:%.3f" % (a, b) for a, b in zip(H.E_LO[1:][r["free1"]], r["e1"][r["free1"]])))
        w3, _ = step4(H.row_weights(A8, bA8, r))
        c3 = G.per_cell(A8, w3, w_ref)
        p3 = F.paired(A8, w3, w_ref)
        cells = {k: v for k, v in c3.items() if np.isfinite(v)}
        print("    mean mass minus the true-spectrum reference: all pairs %+.4f MeV ; cells %s" % (p3[0], " ".join("%+.3f" % v for _, v in sorted(cells.items()))))
        out["method_3b"] = {"chi2": q(r["chi2"], 6), "ndf": r["bins"] - r["parameters"], "index_at_30": [q(x) for x in i30], "index_at_50": [q(x) for x in i50],
                            "e2_by_upper_edge": {str(a): q(b) for a, b in zip(edges2, e2)}, "all_pairs_MeV": q(p3[0], 3), "cells_MeV": {str(k): q(v, 3) for k, v in cells.items()}}
        # attempt 2 with (10, 15)
        spec2, info2 = G.fit_quad(D, A, bA, 10.0, 15.0, F.Y3)
        w2, _ = step4(bA8 * np.exp(spec2.with_mode("freeze").lns(A8["pt_pre"], A8["absy_pre"])))
        c2 = {k: v for k, v in G.per_cell(A8, w2, w_ref).items() if np.isfinite(v)}
        p2 = F.paired(A8, w2, w_ref)
        print(" attempt 2 (10, 15): index at 30: %s ; at 50: %s" % (" ".join("%.2f" % x for x in info2["index_at_30"]), " ".join("%.2f" % x for x in info2["index_at_50"])))
        print("    mean mass minus the reference: all pairs %+.4f MeV ; cells %s" % (p2[0], " ".join("%+.3f" % v for _, v in sorted(c2.items()))))
        out["attempt_2_plateau_10_15"] = {"index_at_30": info2["index_at_30"], "index_at_50": info2["index_at_50"], "all_pairs_MeV": q(p2[0], 3),
                                          "cells_MeV": {str(k): q(v, 3) for k, v in c2.items()}}
        res[world] = out
    res["truth_index"] = {"at_30": [4.47, 4.65, 4.92], "at_50": [5.42, 5.60, 5.87]}
    with open(os.path.join(HERE, "ka_17gev.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
