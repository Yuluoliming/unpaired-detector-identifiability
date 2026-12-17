# -*- coding: utf-8 -*-
"""Probe, follow-up to attempt 2 (sandbox seeds; numbers not to be quoted).

Three things the run of attempt 2 on the data left open:
 1. the scale for a cell-by-cell shift: the data's own statistical error of the window mean mass in each cell
    (window pairs as they are, no background treatment), and how much of each cell lies below the fitted range;
 2. where the curve misses the plateau counts (chi2/ndf was 3 to 8 for (9, 14)): the pulls bin by bin;
 3. the curve fitted up to the highest usable bin instead of 64 GeV (the first try gave nan, see spectrum_fit2.py).
Nothing was predicted for 1 and 2 (they are look-ups).  For 3, written before looking: the mean mass moves by
less than 0.01 MeV overall and by less than 0.03 MeV in every cell.

usage: python -B followup.py <folder with the .bin files>
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spectrum_fit as F  # noqa: E402
import spectrum_fit2 as G  # noqa: E402

P1, P2, q = F.P1, F.P2, F.q
DK = P1.DK


def data_cells():
    acc = {int(c): [0.0, 0.0, 0.0] for c in P1.ONIA}
    for p in sorted(glob.glob(os.path.join(DK.PAIRS, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            pre = (m >= 2.95) & (m < 3.25) & (np.asarray(d["nMuon"]) == 2)
            v = {k: np.asarray(d[k][pre], dtype=np.float64) for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
            m = 1000.0 * m[pre]
        cell = P1.derived(v)["cell"]
        for c in acc:
            x = m[cell == c]
            acc[c][0] += x.size
            acc[c][1] += x.sum()
            acc[c][2] += np.sum(x * x)
    out = {}
    for c, (n, s1, s2) in acc.items():
        sd = np.sqrt(s2 / n - (s1 / n) ** 2)
        out[c] = {"window_pairs": int(n), "std_MeV": q(sd), "error_of_the_mean_MeV": q(sd / np.sqrt(n), 3)}
    return out


def main():
    folder = sys.argv[1]
    A, B = G.load_gun(folder, "A"), G.load_gun(folder, "B")
    M = {k: np.concatenate([A[k], B[k]]) for k in A}
    b = F.base_weight(M["pt_pre"], copies=2)
    D = P2.load_data()
    step4 = F.Step4(D, M)
    cells = data_cells()
    for c in cells:
        m = D["cell"] == c
        tot = D["w"][m].sum()
        cells[c]["signal_pairs"] = q(tot, 7)
        cells[c]["share_of_signal_with_pair_pt_below_22p5"] = q(D["w"][m & (D["pt"] < 22.5)].sum() / tot, 3)
        cells[c]["share_of_signal_with_softer_muon_below_8"] = q(D["w"][m & (D["mu_lo"] < 8.0)].sum() / tot, 3)
        cells[c]["mean_pair_pt_GeV"] = q(np.sum(D["w"][m] * D["pt"][m]) / tot)
    spec, info = G.fit_quad(D, M, b, 9.0, 14.0, F.Y3)
    w_ref, _ = step4(b * np.exp(spec.with_mode("freeze").lns(M["pt_pre"], M["absy_pre"])))
    w_con, _ = step4(b * np.exp(spec.with_mode("continue").lns(M["pt_pre"], M["absy_pre"])))
    w_p3, _ = step4(b * np.exp(F.lns_power(3.0)(M["pt_pre"], M["absy_pre"])))
    d_con, d_p3 = G.per_cell(M, w_con, w_ref), G.per_cell(M, w_p3, w_ref)
    print("cell  pairs   error  share<22.5  share mu_lo<8  mean pT | continue-freeze (in errors) | index 3 - reference (in errors)")
    for c in sorted(cells):
        x = cells[c]
        x["continue_minus_freeze_MeV"], x["index_3_minus_reference_MeV"] = q(d_con[c], 3), q(d_p3[c], 3)
        print(" %3d %8d  %.3f    %.3f       %.3f        %5.1f  |  %+.3f (%+.2f)  |  %+.3f (%+.2f)" % (
            c, x["window_pairs"], x["error_of_the_mean_MeV"], x["share_of_signal_with_pair_pt_below_22p5"], x["share_of_signal_with_softer_muon_below_8"],
            x["mean_pair_pt_GeV"], d_con[c], d_con[c] / x["error_of_the_mean_MeV"], d_p3[c], d_p3[c] / x["error_of_the_mean_MeV"]))
    print("\npulls of the curve, (9, 14), fitted to 64 GeV; bin centres: " + " ".join("%5.1f" % x for x in info["bin_centres_GeV"]))
    for j, row in enumerate(info["pulls"]):
        print("  |y| bin %d: " % j + " ".join("%+5.1f" % x for x in row))
    res = {"cells": {str(k): v for k, v in cells.items()}, "fit_9_14_to_64": info}
    for (L, H) in ((10.0, 15.0), (11.0, 16.0)):
        _, inf = G.fit_quad(D, M, b, L, H, F.Y3)
        print("pulls, (%g, %g); centres: " % (L, H) + " ".join("%5.1f" % x for x in inf["bin_centres_GeV"]))
        for j, row in enumerate(inf["pulls"]):
            print("  |y| bin %d: " % j + " ".join("%+5.1f" % x for x in row))
    spec_top, info_top = G.fit_quad(D, M, b, 9.0, 14.0, F.Y3, top=110.0)
    w_top, _ = step4(b * np.exp(spec_top.with_mode("freeze").lns(M["pt_pre"], M["absy_pre"])))
    pr = F.paired(M, w_top, w_ref)
    d_top = G.per_cell(M, w_top, w_ref)
    print("\ncurve fitted to %s GeV: chi2 %s / %d, index at 50 %s; mean mass minus reference %+.4f; cell by cell: %s" % (
        info_top["fit_range_GeV"], info_top["chi2_per_y_bin"], info_top["ndf"], info_top["index_at_50"], pr[0], " ".join("%+.3f" % d_top[c] for c in sorted(d_top))))
    res["fit_9_14_to_top"] = dict(info_top, mean_mass_minus_reference_MeV=q(pr[0], 3), cell_by_cell={str(k): q(v, 3) for k, v in d_top.items()})
    with open(os.path.join(HERE, "followup.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
