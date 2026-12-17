# -*- coding: utf-8 -*-
"""Probe, follow-up to attempt 3 (sandbox seeds; numbers not to be quoted).

The "shoulder" run of spectrum_fit3.py (pairs below the steps left out) gave, on the data, a harder-muon efficiency
of about 0.86 between 13.5 and 17 GeV relative to above 17 GeV, wherever the anchor was put above 17, and a
spectrum that is steeper at 30 GeV (index 5.4 to 5.5 instead of 5.0) and almost straight.  Two things to settle:
 1. Is the step at 17 GeV visible directly?  Data over model in fine bins of the harder muon pT, softer muon
    >= 8.5 GeV, the model being the gun with the spectrum of the anchor (14, 20) and NO efficiency, normalised to
    the region above 20 GeV.  No prediction: a look-up.
 2. What does it do to the mass?  Written before looking (2026-11-28, 00:16), new spectrum (anchor (14, 20),
    delta 0) minus the reference of attempt 2 with (10, 15), freeze:
      all pairs between +0.005 and +0.04 MeV; each of the eight large cells between -0.01 and +0.06 MeV;
      each of the four low-pT cells between -0.05 and +0.10 MeV;
      delta -0.5 against delta +0.5 on the new spectrum: below 0.06 MeV in the low-pT cells, below 0.005 elsewhere.

usage: python -B followup2.py <folder with the .bin files>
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

P2, q = F.P2, F.q


def main():
    folder = sys.argv[1]
    A, B = G.load_gun(folder, "A"), G.load_gun(folder, "B")
    M = {k: np.concatenate([A[k], B[k]]) for k in A}
    b = F.base_weight(M["pt_pre"], copies=2)
    D = P2.load_data()
    agg_all = H.aggregate(M, b)
    m = (H.E_LO[agg_all["ilo"]] >= 8.5 - 1e-9) & (H.E_HI[agg_all["ihi"]] >= 13.5 - 1e-9)
    agg = {k: v[m] for k, v in agg_all.items()}
    keep = (D["mu_lo"] >= 8.5) & (D["mu_hi"] >= 13.5)
    dh = H.data_hists(D, keep)
    fits = {a: H.fit(agg, dh, a[0], a[1], delta=0.0) for a in ((13.0, 18.0), (14.0, 20.0))}
    r = fits[(14.0, 20.0)]
    res = {}

    # 1. the step, directly
    win = (M["mass"] >= 2.95) & (M["mass"] < 3.25)
    w_spec = H.row_weights(M, b, r)
    for name, var, cond_d, cond_m, edges in (
            ("harder muon pT, softer >= 8.5", "mu_hi", D["mu_lo"] >= 8.5, win & (M["mu_lo"] >= 8.5), np.arange(13.0, 24.01, 0.5)),
            ("softer muon pT, harder >= 20", "mu_lo", D["mu_hi"] >= 20.0, win & (M["mu_hi"] >= 20.0), np.arange(7.0, 18.01, 0.5))):
        hd = np.histogram(D[var][cond_d], bins=edges, weights=D["w"][cond_d])[0]
        ed = np.sqrt(np.histogram(D[var][cond_d], bins=edges, weights=D["w"][cond_d] ** 2)[0])
        hm = np.histogram(M[var][cond_m], bins=edges, weights=w_spec[cond_m])[0]
        top = edges[:-1] >= (20.0 if var == "mu_hi" else 14.0)
        ratio = hd / hm * (hm[top].sum() / hd[top].sum())
        print("data over model, %s (normalised above %g):" % (name, 20.0 if var == "mu_hi" else 14.0))
        print("   lower edges: " + " ".join("%5.1f" % x for x in edges[:-1]))
        print("   ratio      : " + " ".join("%5.3f" % x for x in ratio))
        print("   error      : " + " ".join("%5.3f" % x for x in ratio * ed / hd))
        res["data_over_model_" + var] = {"lower_edges": [q(x, 4) for x in edges[:-1]], "ratio": [q(x, 4) for x in ratio], "relative_error": [q(x, 2) for x in ed / hd]}

    # 2. the mass
    step4 = F.Step4(D, M)
    spec2, _ = G.fit_quad(D, M, b, 10.0, 15.0, F.Y3)
    w_ref, _ = step4(b * np.exp(spec2.with_mode("freeze").lns(M["pt_pre"], M["absy_pre"])))
    print("\nmean mass minus the reference of attempt 2 ((10, 15), freeze), MeV:")
    for a, rr in fits.items():
        for dd in (0.0, -0.5, 0.5):
            w, _ = step4(H.row_weights(M, b, rr, dd))
            name = "anchor (%g, %g), delta %+g" % (a[0], a[1], dd)
            res[name] = {"cells": H.cells_line(name, G.per_cell(M, w, w_ref)), "all_pairs": q(F.paired(M, w, w_ref)[0], 3)}
            print("       all pairs: %+.4f ; every cell: %s" % (F.paired(M, w, w_ref)[0], " ".join("%+.3f" % v for _, v in sorted(G.per_cell(M, w, w_ref).items()))))
    with open(os.path.join(HERE, "followup2.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
