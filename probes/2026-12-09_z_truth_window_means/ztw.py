# -*- coding: utf-8 -*-
"""The Z truth sample against the full simulation's generator level: the mean mass inside the window, per cell
(probe; CPU; an extension of probes/2026-12-04_remaining_nonclosure/rn_z_truth_shape.py, whose loaders it imports)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.

Why.  The thesis still carries "26 +- 8 MeV" between the full simulation's generator and Pythia 8 as a generator
uncertainty; that number was taken with a Pythia sample at 14 TeV.  On 2026-12-04 the 8 TeV sample (ZTG1-r, weights
A x T x U) was compared with the full simulation's generator level in shape: the peak sits 34.80 +- 1.28 MeV higher
in the full simulation (the difference of the two width conventions) and its line is 2 to 3 % lower in both wings.
What was not read is the quantity the fit uses: the mean mass inside the window 81-101 GeV, per cell.

What is done
  full simulation  generated masses of the pairs of sim12353_muons_v1 (caliber B', exactly two muons, opposite sign;
                   the three splits), cells from the generated muons, as rn_z_truth_shape.fullsim().
  ours             the pool of the twelve-parameter engine (ZTG1-r) with weights A x T x U, and unweighted.
  read             per cell and for the five cells: mean of m inside [81, 101), full simulation minus ours, (a) as
                   they are, (b) with the measured 34.80 MeV taken off the full simulation's masses.  Errors: standard
                   error of the mean for the full simulation, sqrt(sum w^2 (m - mean)^2) / sum w for ours.

Known answers (gates)
  KW1  the full simulation's pairs of the val and test splits: 488,819 and 490,878 (studies/G3-r/S2_pool.json).
  KW2  from the pairs, the region ratio of the record is reproduced: (full simulation, all splits, shifted) over
       (ours, weighted) at 97-101 GeV, both normalised inside 81-101, five cells: rn_z_truth_shape.json -> PT5, to 1e-9.
Predictions, written before the run (2026-12-09; probabilities mine)
  PW1 (0.7)  as they are: the difference is between +20 and +45 MeV in each of the five cells.
  PW2 (0.6)  with the shift taken off: within 8 MeV of zero in each cell.
  PW3 (0.6)  with the shift taken off, five cells: within 4 MeV of zero.
usage: python -B ztw.py -> ztw.json
"""
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
RN = os.path.join(PROBES, "2026-12-04_remaining_nonclosure")
sys.path.insert(0, RN)
import rn_z_truth_shape as T  # noqa: E402

LO, HI = 81.0, 101.0


def wmean(m, w):
    k = (m >= LO) & (m < HI)
    m, w = m[k], (np.ones(int(k.sum())) if w is None else w[k])
    mu = float(np.sum(w * m) / np.sum(w))
    return mu, float(np.sqrt(np.sum(w * w * (m - mu) ** 2)) / np.sum(w)), float(np.sum(w)), int(k.sum())


def main():
    t0 = time.time()
    rec = json.load(open(os.path.join(RN, "rn_z_truth_shape.json"), encoding="utf-8"))
    shift = float(rec["offset_GeV"]["full_simulation_minus_ours"])
    fs, fs_all, counts = T.fullsim()
    kw1 = bool(counts["val"] == 488819 and counts["test"] == 490878)
    out = {"label": "probe; mean generated mass inside 81-101 GeV, full simulation's generator level against our truth sample", "window_GeV": [LO, HI],
           "shift_GeV_from_the_record": shift, "known_answers": {"KW1": {"counts": counts, "pass": kw1}}, "cells": {}, "predictions": {}}
    print("KW1 %s %s" % ("pass" if kw1 else "FAIL", counts), flush=True)
    ma, ca = T.mass(*fs_all), T.cell_of(fs_all[0], fs_all[1], fs_all[3], fs_all[4])
    import tp_build as B  # noqa: F401,E402  (paths of the builders)
    import zt_build_ref as ZB  # noqa: E402
    pool, W, nf = ZB.build_pool()
    n = int(pool["n"])
    g = lambda k, sl: np.asarray(pool[k][sl], dtype=np.float64)
    a, b = slice(0, n), slice(n, 2 * n)
    mo = T.mass(g("gpt", a), g("eta", a), g("phi", a), g("gpt", b), g("eta", b), g("phi", b))
    co = T.cell_of(g("gpt", a), g("eta", a), g("gpt", b), g("eta", b))
    w = np.asarray(W["ATU"], dtype=np.float64)
    print("full simulation %d pairs, ours %d pairs; %.0f s" % (ma.size, n, time.time() - t0), flush=True)

    # KW2: the record's region ratio from the pairs
    in5, on5 = np.isin(ca, T.CELLS), np.isin(co, T.CELLS)
    ms = ma[in5] - shift
    num = np.sum((ms >= 97) & (ms < 101)) / np.sum((ms >= 81) & (ms < 101))
    mo5, w5 = mo[on5], w[on5]
    den = np.sum(w5[(mo5 >= 97) & (mo5 < 101)]) / np.sum(w5[(mo5 >= 81) & (mo5 < 101)])
    r_here, r_rec = float(num / den), float(rec["PT5"]["R_97_101_shifted_all"][0])
    kw2 = bool(abs(r_here / r_rec - 1.0) < 1e-9)
    out["known_answers"]["KW2"] = {"here": r_here, "record": r_rec, "pass": kw2}
    print("KW2 %s  here %.9f record %.9f" % ("pass" if kw2 else "FAIL", r_here, r_rec), flush=True)
    if not (kw1 and kw2):
        out["stopped"] = "a known answer failed; nothing below was run"
        json.dump(out, open(os.path.join(HERE, "ztw.json"), "w", encoding="utf-8"), indent=1)
        raise SystemExit("KNOWN ANSWER FAILED: stop.")

    def row(mf, mk_f, mk_o):
        f0 = wmean(mf[mk_f], None)
        f1 = wmean(mf[mk_f] - shift, None)
        ow = wmean(mo[mk_o], w[mk_o])
        ou = wmean(mo[mk_o], None)
        e = float(np.hypot(f0[1], ow[1]))
        return {"full_simulation_mean_GeV": f0[0], "full_simulation_err_GeV": f0[1], "full_simulation_pairs": f0[3],
                "ours_weighted_mean_GeV": ow[0], "ours_weighted_err_GeV": ow[1], "ours_unweighted_mean_GeV": ou[0], "ours_pairs": ow[3],
                "difference_as_they_are_MeV": 1e3 * (f0[0] - ow[0]), "difference_shift_removed_MeV": 1e3 * (f1[0] - ow[0]), "difference_err_MeV": 1e3 * e,
                "difference_to_ours_unweighted_shift_removed_MeV": 1e3 * (f1[0] - ou[0]), "weights_move_ours_by_MeV": 1e3 * (ow[0] - ou[0])}

    for c in T.CELLS:
        out["cells"][str(c)] = row(ma, ca == c, co == c)
    out["five_cells"] = row(ma, in5, on5)
    rows = [out["cells"][str(c)] for c in T.CELLS]
    out["predictions"]["PW1"] = {"values_MeV": [r["difference_as_they_are_MeV"] for r in rows], "hit": bool(all(20.0 < r["difference_as_they_are_MeV"] < 45.0 for r in rows))}
    out["predictions"]["PW2"] = {"values_MeV": [r["difference_shift_removed_MeV"] for r in rows], "hit": bool(all(abs(r["difference_shift_removed_MeV"]) < 8.0 for r in rows))}
    out["predictions"]["PW3"] = {"value_MeV": out["five_cells"]["difference_shift_removed_MeV"], "hit": bool(abs(out["five_cells"]["difference_shift_removed_MeV"]) < 4.0)}
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "ztw.json"), "w", encoding="utf-8"), indent=1)
    for name, r in [(str(c), out["cells"][str(c)]) for c in T.CELLS] + [("five", out["five_cells"])]:
        print("cell %-4s full sim %.5f  ours %.5f (unweighted %.5f) | difference %+6.1f MeV, shift removed %+5.1f +- %.1f MeV | weights move ours %+5.1f MeV | pairs %d / %d" % (
            name, r["full_simulation_mean_GeV"], r["ours_weighted_mean_GeV"], r["ours_unweighted_mean_GeV"], r["difference_as_they_are_MeV"], r["difference_shift_removed_MeV"],
            r["difference_err_MeV"], r["weights_move_ours_by_MeV"], r["full_simulation_pairs"], r["ours_pairs"]))
    for k, v in out["predictions"].items():
        print(k, "hit" if v["hit"] else "MISS", {a: ([round(x, 1) for x in b] if isinstance(b, list) else round(b, 1)) for a, b in v.items() if a != "hit"})
    print("wall %.0f s" % out["wall_s"])


if __name__ == "__main__":
    main()
