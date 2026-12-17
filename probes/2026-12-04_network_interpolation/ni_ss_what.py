# -*- coding: utf-8 -*-
"""What the same-sign pairs with one muon without a global track are (probe; data only; CPU).

Label: probe; my check (Fable).  Follows ni_ss_kept.py: 89% of the same-sign pairs of the charmonium range have one
muon without a global track (opposite sign: 16%).  Question: are they one muon reconstructed twice?
Written before the run (2026-12-04):
  hypothesis H  the muon without a global track is a second reconstruction of the SAME muon (same charge, hence a
                same-sign pair), with a poorly measured direction.
  PW1 (0.6)  if H holds, pT(muon without track) / pT(muon with track) of these same-sign pairs peaks near 1: more than
             half of them between 0.8 and 1.25; for the opposite-sign pairs of the same class fewer than 40%.
  PW2 (0.6)  the same-sign pairs of this class are closer in eta than in phi (|d eta| median below |d phi| median),
             because a stand-alone direction is poorest in the bending plane.
  PW3 (0.5)  their share grows with the cell's pT: above 90% in the four cells of 15 to 40 GeV, below 70% in the four
             cells of 8 to 15 GeV.
Reads D:/otus_program_data/dimuon_dxy_v1/charm_*.npz and dimuon_dxy_v1_ss/charm_*.npz -> ni_ss_what.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_heldout_interpolation"))
import ho_common as H  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def load(folder):
    out = {}
    for tag in "BC":
        z = np.load(os.path.join(folder, "charm_%s.npz" % tag))
        for k in z.files:
            out.setdefault(k, []).append(z[k])
    d = {k: np.concatenate(v).astype(np.float64) for k, v in out.items()}
    cell = grid.assign(d["pt1"], d["eta1"], d["pt2"], d["eta2"])["cell"]
    sel = np.isin(cell, H.ONIA_CELLS) & (np.minimum(d["pt1"], d["pt2"]) >= 8.0) & (np.maximum(d["pt1"], d["pt2"]) >= 13.0) & (d["m"] >= 2.6) & (d["m"] < 4.1)
    has = lambda r, s: (np.abs(d[r]) < 50.0) & (d[s] > 0) & (d[s] < 10.0)
    h1, h2 = has("dxy1", "dxyErr1"), has("dxy2", "dxyErr2")
    dphi = np.abs((d["phi1"] - d["phi2"] + np.pi) % (2 * np.pi) - np.pi)
    deta = np.abs(d["eta1"] - d["eta2"])
    return {"sel": sel, "cell": cell, "h1": h1, "h2": h2, "pt1": d["pt1"], "pt2": d["pt2"], "eta1": d["eta1"], "eta2": d["eta2"], "dphi": dphi, "deta": deta, "m": d["m"]}


def main():
    S = {"same-sign": load("D:/otus_program_data/dimuon_dxy_v1_ss"), "opposite-sign": load("D:/otus_program_data/dimuon_dxy_v1")}
    out = {"label": "probe; data only", "samples": {}}
    q = lambda a: [float(v) for v in np.percentile(a, [16, 50, 84])]
    for name, d in S.items():
        s = d["sel"]
        one = s & (d["h1"] ^ d["h2"])
        two = s & d["h1"] & d["h2"]
        wo_first = one & ~d["h1"]
        ratio = np.where(wo_first, d["pt1"] / d["pt2"], d["pt2"] / d["pt1"])[one]           # without / with
        eta_wo = np.abs(np.where(wo_first, d["eta1"], d["eta2"]))[one]
        r2 = (np.minimum(d["pt1"], d["pt2"]) / np.maximum(d["pt1"], d["pt2"]))[two]
        rec = {"pairs": int(s.sum()), "one_without_track": int(one.sum()), "both_with_track": int(two.sum()),
               "ratio_pt_without_over_with_16_50_84": q(ratio), "share_ratio_0p8_to_1p25": float(((ratio > 0.8) & (ratio < 1.25)).mean()),
               "muon_without_track_is_the_softer": float((ratio < 1).mean()),
               "abs_eta_of_muon_without_track_16_50_84": q(eta_wo),
               "share_abs_eta_of_muon_without_track_below_0p3": float((eta_wo < 0.3).mean()),
               "one_without: deta_16_50_84": q(d["deta"][one]), "one_without: dphi_16_50_84": q(d["dphi"][one]),
               "both_with: deta_16_50_84": q(d["deta"][two]), "both_with: dphi_16_50_84": q(d["dphi"][two]),
               "both_with: softer_over_harder_16_50_84": q(r2), "share_one_without_by_cell": {}}
        for c in H.ONIA_CELLS:
            inc = s & (d["cell"] == c)
            rec["share_one_without_by_cell"][str(c)] = float((one & inc).sum() / max(inc.sum(), 1))
        # eta of the muon without track, in 12 bins of |eta| (0.2 wide): where they sit
        rec["abs_eta_of_muon_without_track_hist_0p2"] = np.histogram(eta_wo, np.linspace(0, 2.4, 13))[0].tolist()
        eta_w = np.abs(np.where(wo_first, d["eta2"], d["eta1"]))[one]
        rec["abs_eta_of_muon_with_track_hist_0p2"] = np.histogram(eta_w, np.linspace(0, 2.4, 13))[0].tolist()
        out["samples"][name] = rec
        print(name)
        for k, v in rec.items():
            print("   %-48s %s" % (k, json.dumps(v) if not isinstance(v, float) else "%.4f" % v))
    a, b = out["samples"]["same-sign"], out["samples"]["opposite-sign"]
    sh = a["share_one_without_by_cell"]
    out["tests"] = {"PW1": {"same_sign": a["share_ratio_0p8_to_1p25"], "opposite_sign": b["share_ratio_0p8_to_1p25"],
                            "hit": bool(a["share_ratio_0p8_to_1p25"] > 0.5 and b["share_ratio_0p8_to_1p25"] < 0.4)},
                    "PW2": {"deta_median": a["one_without: deta_16_50_84"][1], "dphi_median": a["one_without: dphi_16_50_84"][1],
                            "hit": bool(a["one_without: deta_16_50_84"][1] < a["one_without: dphi_16_50_84"][1])},
                    "PW3": {"by_cell": sh, "hit": bool(all(sh[str(c)] > 0.9 for c in (3, 8, 13, 18)) and all(sh[str(c)] < 0.7 for c in (2, 7, 12, 17)))}}
    print("tests: " + json.dumps(out["tests"]))
    json.dump(out, open(os.path.join(HERE, "ni_ss_what.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
