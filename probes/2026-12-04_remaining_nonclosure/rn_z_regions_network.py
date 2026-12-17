# -*- coding: utf-8 -*-
"""Does the network route's model leave the Z's excess at 97-101 GeV too?  (probe; CPU, stored templates, no pass)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: with c = s = 0 the twelve-parameter model leaves +3.47 +- 0.45 % of signal at 97-101 GeV in the cells 4 + 9
(pairs with mean |eta| < 1.2 and mean pT above 40 GeV; rn_z_regions.json).  It is not the truth line shape
(rn_z_truth_shape.json) and not a defect of the kernel against the full simulation (rn_z_kernel_vs_fullsim.json).
One candidate left that can be tested with stored arrays: the structure in eta and phi that the twelve-parameter
family lacks (2026-12-03: the family does not describe the Z's phi rows).  The network route's model has that
structure (fields E, O on 48 x 96 cells, K and L per eta row, the kernel without the simulated map, the direction
term) and was histogrammed on the same Z pool with the same weights A x T x U on 2026-12-04
(probes/2026-12-04_network_interpolation/ni_model.py -> ni_Z.npz; 0.1 GeV bins, 14 classes of pair pT):
    B     the bare kernel, no field, no direction term
    N     the main model: fields of the 2 sigma68 window, wide prior of the scale, direction term
    N15, N25, Nfz   fields of the windows 1.5 sigma68, 2.5 sigma68 and the frozen window
    V0, V1          the kernel with its simulated map at theta = 0 and at kbase3's twelve parameters
If the excess is gone with N it belongs to what N has and the family lacks; if it stays it is not that.

What is done: the per-cell fit of rn_z_shape.py, unchanged (opposite sign = N f + (k0 + k1 x) same sign over the 60
bins of 1 GeV, weights 1 / (d + k^2 ss) iterated; data = the layer's cache of the twelve-parameter side), with the
share f from each stored template (0.1 GeV bins summed to 1 GeV, pT classes summed); then the regions of
rn_z_regions.py and, new here, the excess in pairs (data signal minus model signal) per region.

Known answers, written before the run (2026-12-04):
  KW1 (gates)  the machinery: with f from rn_z_shape.npz's hist_zh the table of ratios equals rn_z_regions.json's
               (model zh, the three sums) to 1e-9.
  KW2          the two probes look at the same data: the opposite-sign counts of ni_data.npz (Z_os, summed over the pT
               classes, 0.5 GeV bins summed to 1 GeV) equal the layer's cache per cell and bin.  If they do not, the
               difference is reported and the layer's data are used all the same (they are what the twelve-parameter
               fit sees).
Predictions, written before the run (probabilities mine).  "Excess" = data signal / model signal - 1 at 97-101 GeV in
cells 4 + 9; it is +3.47 +- 0.45 % with zh.
  PW1 (0.6)  with N the excess is still more than 3 of its errors above zero: no field of the route describes it.
  PW2 (0.6)  N's binned chi2 summed over the five cells is lower than zh's (588.0) by more than 30: the structure in
             eta and phi describes the rest of the peak better.
  PW3 (0.6)  with the bare kernel B the excess is above +2 %.
  PW4 (0.6)  the excess in pairs at 97-101 GeV in cells 8 + 13 with zh is not negative by more than 2 of its errors:
             the pairs that are too many in the cells above 40 GeV are not missing in the cells below (it is not a
             migration across the boundary of the mean pT).
usage: python -B rn_z_regions_network.py -> rn_z_regions_network.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TP = os.path.join(ROOT, "2026-12-04_twelve_parameters_under_the_rule")
NI = os.path.join(ROOT, "2026-12-04_network_interpolation")
NIZ = "D:/otus_program_data/probe_cache/network_interpolation_2026-12-04/ni_Z.npz"
MRES, NB = 91.1876, 60
REGIONS = ((76, 81), (81, 85), (85, 89), (89, 93), (93, 97), (97, 101), (101, 106))
CELLS = (4, 8, 9, 13, 14)
GROUPS = ("4+9", "8+13", "five")


def bin_fit(d, ss, f, x):
    """opposite sign = N f + (k0 + k1 x) same sign; weights 1 / (d + k^2 ss); as rn_z_shape.bin_fit."""
    k = np.ones_like(d)
    for _ in range(4):
        wgt = 1.0 / np.maximum(d + k * k * ss, 1.0)
        A = np.stack([f, ss, x * ss], axis=1)
        p = np.linalg.solve(A.T @ (A * wgt[:, None]), A.T @ (wgt * d))
        k = p[1] + p[2] * x
    pull = (d - A @ p) * np.sqrt(wgt)
    return p, pull


def table(shares, osz, ssz, cen, xn):
    """shares: {cell: f over the 60 bins}.  Returns per cell and per group: ratio, its error, excess in pairs, its error; chi2."""
    acc = {g: {r: np.zeros(3) for r in REGIONS} for g in GROUPS}
    cells, chi2 = {}, {}
    for i, c in enumerate(CELLS):
        d, s = osz[i, 0], ssz[i, 0]
        p, pull = bin_fit(d, s, shares[c], xn)
        k = p[1] + p[2] * xn
        sig, mod, vard = d - k * s, p[0] * shares[c], d + k * k * s
        chi2[str(c)] = float(pull @ pull)
        row = {}
        for r in REGIONS:
            kk = (cen > r[0]) & (cen < r[1])
            v = np.array([sig[kk].sum(), mod[kk].sum(), vard[kk].sum()])
            row["%d-%d" % r] = [float(v[0] / v[1]), float(np.sqrt(v[2]) / v[1]), float(v[0] - v[1]), float(np.sqrt(v[2]))]
            for g in acc:
                if g == "five" or str(c) in g.split("+"):
                    acc[g][r] += v
        cells[str(c)] = row
    sums = {g: {"%d-%d" % r: [float(v[0] / v[1]), float(np.sqrt(v[2]) / v[1]), float(v[0] - v[1]), float(np.sqrt(v[2]))] for r, v in acc[g].items()} for g in acc}
    return {"cells": cells, "sums": sums, "chi2": chi2, "chi2_five": float(sum(chi2.values()))}


def main():
    cache = np.load(os.path.join(TP, "layer_all_cs0", "cache.npz"))
    osz, ssz = cache["os_Z"], cache["ss_Z"]
    cen = 60.5 + np.arange(NB)
    xn = (cen - MRES) / 30.0
    out = {"label": "probe; the Z signal per region against the network route's stored templates", "regions": ["%d-%d" % r for r in REGIONS],
           "columns": ["data signal / model signal", "its error", "data signal - model signal (pairs)", "its error"], "models": {}}
    # KW1: the machinery on the twelve-parameter model zh
    zs = np.load(os.path.join(HERE, "rn_z_shape.npz"))
    zc = [int(c) for c in zs["cells"]]
    sh = {c: zs["hist_zh"][zc.index(c), :, 0] / zs["hist_zh"][zc.index(c), :, 0].sum() for c in CELLS}
    tz = table(sh, osz, ssz, cen, xn)
    ref = json.load(open(os.path.join(HERE, "rn_z_regions.json"), encoding="utf-8"))["models"]["zh"]["sums"]
    worst = max(abs(tz["sums"][g][r][0] - ref[g][r][0]) for g in GROUPS for r in ref[g])
    out["KW1"] = {"largest_difference": float(worst), "pass": bool(worst < 1e-9)}
    print("KW1", json.dumps(out["KW1"]), flush=True)
    if worst >= 1e-9:
        json.dump(out, open(os.path.join(HERE, "rn_z_regions_network.json"), "w", encoding="utf-8"), indent=1)
        raise SystemExit("KNOWN ANSWER FAILED: stop.")
    out["models"]["zh"] = tz
    # KW2: the same data?
    nd = np.load(os.path.join(NI, "ni_data.npz"))
    zo = nd["Z_os"]                                             # (20 cells, 14 pT classes, 120 bins of 0.5 GeV)
    mine = np.stack([zo[c].sum(axis=0).reshape(NB, 2).sum(axis=1) for c in CELLS])
    theirs = np.stack([osz[i, 0] for i in range(len(CELLS))])
    dd = mine - theirs
    out["KW2"] = {"largest_difference_in_a_bin": float(np.max(np.abs(dd))), "pairs_60_120": [float(mine.sum()), float(theirs.sum())],
                  "per_cell_60_120": {str(c): [float(mine[i].sum()), float(theirs[i].sum())] for i, c in enumerate(CELLS)}, "pass": bool(np.max(np.abs(dd)) == 0)}
    print("KW2", json.dumps(out["KW2"]), flush=True)
    # the stored templates
    z = np.load(NIZ)
    tcells = [int(c) for c in z["cells"]]
    ed = z["edges"]
    assert ed.size == 601 and abs(ed[0] - 60.0) < 1e-9 and abs(ed[-1] - 120.0) < 1e-9
    for v in [str(x) for x in z["variants"]]:
        h = z[v][0]                                             # sum of weights: (cells, pT classes, 600 bins)
        sh = {}
        for c in CELLS:
            f = h[tcells.index(c)].sum(axis=0).reshape(NB, 10).sum(axis=1)
            sh[c] = f / f.sum()
        out["models"][v] = table(sh, osz, ssz, cen, xn)
    for t, m in out["models"].items():
        print("model %-5s chi2 per cell %s  five %.1f" % (t, " ".join("%6.1f" % m["chi2"][str(c)] for c in CELLS), m["chi2_five"]))
        for g in GROUPS:
            print("   %-5s ratio - 1 (%%): " % g + "  ".join("%+5.2f+-%.2f" % (100 * (x[0] - 1), 100 * x[1]) for x in m["sums"][g].values()))
        print("   4+9   excess (pairs):  " + "  ".join("%+6.0f+-%.0f" % (x[2], x[3]) for x in m["sums"]["4+9"].values()))
        print("   8+13  excess (pairs):  " + "  ".join("%+6.0f+-%.0f" % (x[2], x[3]) for x in m["sums"]["8+13"].values()))
    e = lambda t, g: out["models"][t]["sums"][g]["97-101"]
    out["PW1"] = {"N": e("N", "4+9"), "hit": bool(e("N", "4+9")[0] - 1 > 3 * e("N", "4+9")[1])}
    out["PW2"] = {"chi2_N": out["models"]["N"]["chi2_five"], "chi2_zh": out["models"]["zh"]["chi2_five"],
                  "hit": bool(out["models"]["zh"]["chi2_five"] - out["models"]["N"]["chi2_five"] > 30)}
    out["PW3"] = {"B": e("B", "4+9"), "hit": bool(e("B", "4+9")[0] - 1 > 0.02)}
    out["PW4"] = {"zh_8+13_pairs": e("zh", "8+13")[2:], "zh_4+9_pairs": e("zh", "4+9")[2:], "hit": bool(e("zh", "8+13")[2] > -2 * e("zh", "8+13")[3])}
    for k in ("PW1", "PW2", "PW3", "PW4"):
        print(k, json.dumps(out[k]))
    json.dump(out, open(os.path.join(HERE, "rn_z_regions_network.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
