# -*- coding: utf-8 -*-
"""What is left of the Z's excess: the pairs with a muon that fails the tight identification  (probe; CPU)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.

zw_refit.py left 1,078 +- 255 pairs at 97-101 GeV in cells 4 + 9 after the data were restricted to the kernel's kind
of muons (variant P) and showed that pairs with two tight muons (TauPlusX, variant T) carry no excess there.  This
script asks whether the class "P, but at least one muon fails the tight identification" is larger or wider in data
than in the full simulation the kernel was learned from.  DoubleMuParked has no identification flags; TauPlusX has
them, and its variants A, G, P give the same excess as DoubleMuParked's to a few pairs (zw_refit.json).

  data        TauPlusX, variant P, cells 4 + 9.  Background removed per bin with k x same sign, k from the variant-P
              fit of TauPlusX (one k for both classes: an approximation, varied below from k = 1 to k = 3).
  simulation  DYJetsToLL.root, the same extraction and variant, opposite sign, no background.
  read        per mass region: the share of the class; its surplus over what the peak's share (89-93 GeV) predicts,
              surplus = N_class(r) - N_tight(r) x [N_class / N_tight](peak), in data, and what the simulation's class
              would give for the data's tight pairs, N_tight,data(r) x ([N_class / N_tight]_sim(r) - [...]_sim(peak)).

Seen before this was written: the same quantity WITHOUT background subtraction (data +2,890, simulation's class
+1,373, difference +1,517 +- 106 pairs at 97-101) and the same-sign counts of the two classes (187 tight, 340 not).
Prediction, informed by those (2026-12-09)
  PT1 (0.6)  with the background removed, data minus simulation at 97-101 is between 500 and 1,200 pairs.
  PT2 (0.6)  the same difference is positive by more than 3 of its errors in 85-89 and in 93-97 as well (the class is
             wider in data on both sides of the peak, not only at 97-101).
usage: python -B zw_tight.py -> zw_tight.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zw_global as G  # noqa: E402
import zw_refit as R  # noqa: E402

CS = (4, 9)


def main():
    hist = np.load(os.path.join(G.RN, "rn_z_shape.npz"))["hist_zh"]
    tau, dy = R.load(["tauB", "tauC"]), R.load(["dy"])
    o, s = R.hists(tau, "P")
    rec, _ = G.analyse(o, s, hist)
    oT, sT = R.hists(tau, "P", tau["T"])
    oN, sN = R.hists(tau, "P", ~tau["T"])
    dT, _ = R.hists(dy, "P", dy["T"])
    dN, _ = R.hists(dy, "P", ~dy["T"])
    out = {"label": "probe; the class of pairs with a muon failing the tight identification, data against the full simulation (variant P, cells 4 + 9)",
           "k0_of_the_fit": {str(c): rec[str(c)]["k0"] for c in CS}, "regions": {}, "predictions": {}}

    def table(kscale):
        rec2 = {str(c): {"k0": rec[str(c)]["k0"] * kscale[0] + kscale[1], "k1": rec[str(c)]["k1"] * kscale[0]} for c in CS}
        pT, vpT = R.sub_sum(oT, sT, rec2, CS, 89, 93)
        pN, vpN = R.sub_sum(oN, sN, rec2, CS, 89, 93)
        rp, vrp = pN / pT, vpN / pT ** 2 + pN ** 2 * vpT / pT ** 4
        qs_p = R.region_sum(dN, CS, 89, 93) / R.region_sum(dT, CS, 89, 93)
        rows = {}
        for r, (lo, hi) in zip(R.REG, G.REGIONS):
            nT, vT = R.sub_sum(oT, sT, rec2, CS, lo, hi)
            nN, vN = R.sub_sum(oN, sN, rec2, CS, lo, hi)
            a, b = R.region_sum(dN, CS, lo, hi), R.region_sum(dT, CS, lo, hi)
            sd, vsd = nN - nT * rp, vN + rp * rp * vT + nT * nT * vrp
            ss, vss = nT * (a / b - qs_p), (nT / b) ** 2 * a
            rows[r] = {"share_data": nN / (nN + nT), "share_simulation": a / (a + b), "surplus_data": sd, "surplus_data_err": float(np.sqrt(vsd)),
                       "surplus_with_the_simulations_class": ss, "its_err": float(np.sqrt(vss)), "difference": sd - ss, "difference_err": float(np.sqrt(vsd + vss)),
                       "tight_pairs_data": nT, "class_pairs_data": nN, "same_sign_tight": R.region_sum(sT, CS, lo, hi), "same_sign_class": R.region_sum(sN, CS, lo, hi)}
        return rows, rp, qs_p

    rows, rp, qs_p = table((1.0, 0.0))
    out["regions"] = rows
    out["class_over_tight_at_the_peak"] = {"data": rp, "simulation": qs_p}
    out["with_k_equal_1"] = {r: q["difference"] for r, q in table((0.0, 1.0))[0].items()}
    out["with_k_equal_3"] = {r: q["difference"] for r, q in table((0.0, 3.0))[0].items()}
    w = rows["97-101"]
    out["predictions"]["PT1"] = {"difference": w["difference"], "err": w["difference_err"], "hit": bool(500.0 < w["difference"] < 1200.0)}
    out["predictions"]["PT2"] = {r: [rows[r]["difference"], rows[r]["difference_err"]] for r in ("85-89", "93-97")}
    out["predictions"]["PT2"]["hit"] = bool(all(rows[r]["difference"] > 3 * rows[r]["difference_err"] for r in ("85-89", "93-97")))
    json.dump(out, open(os.path.join(HERE, "zw_tight.json"), "w", encoding="utf-8"), indent=1)
    print("class over tight at the peak: data %.4f, simulation %.4f" % (rp, qs_p))
    for r, q in rows.items():
        print("  %-8s share data %.4f sim %.4f | surplus data %+6.0f +- %3.0f, simulation's class %+6.0f +- %3.0f, difference %+6.0f +- %3.0f  (k=1: %+6.0f, k=3: %+6.0f)" % (
            r, q["share_data"], q["share_simulation"], q["surplus_data"], q["surplus_data_err"], q["surplus_with_the_simulations_class"], q["its_err"], q["difference"],
            q["difference_err"], out["with_k_equal_1"][r], out["with_k_equal_3"][r]))
    for k, v in out["predictions"].items():
        print(k, "hit" if v["hit"] else "MISS", {a: b for a, b in v.items() if a != "hit"})


if __name__ == "__main__":
    main()
