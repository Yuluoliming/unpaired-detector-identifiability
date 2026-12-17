# -*- coding: utf-8 -*-
"""How far can a reweighting of the J/psi pool move the model's per-cell window mean?

The question behind this probe (2026-11-29 06:40 PST): the twelve-parameter fit on data leaves
window-mean pulls of four to six sigma, alternating in sign from cell to cell, and the leading
suspect is the old step4 recipe weight the pool still carries. Before rebuilding the pool with the v5
weight, measure the largest mean shift any reweighting of this size could produce: compare the pool as
it is (old step4 weights) with the same pool flat-weighted (every row that has a positive weight
counted once), which is a hundred-per-cent reweighting and therefore an upper bound on the v5 change.

Known answers written before running (2026-11-29 06:40 PST):
  S1  no cell's window mean moves by more than 2.5 MeV between the two weightings.  Probability 0.5.
  S2  the window variance moves by less than 3% in every cell.  Probability 0.6.
  S3  the window fraction (fw) moves by less than 1% relative in every cell.  Probability 0.7.

usage:  python -B jpsi_wt_sens.py [stride]      (GPU)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "probes", "2026-11-29_background_layer"))
import bg_layer as BL   # noqa: E402
import kbackend as KB   # noqa: E402

STRIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 40
OUT = os.path.join(HERE, "jpsi_wt_sens.json")


def main():
    t0 = time.time()
    z, j, wj = BL.pools()
    print("pool %d rows ; old weight sum %.6g" % (j["n"], wj.sum()), flush=True)
    res = {}
    for tag, w in (("old", wj), ("flat", np.ones_like(wj))):
        sums, meta = KB.model_cell_sums("J", None, j, w, stride=STRIDE)
        mom = KB.moments(sums, "J")
        print(" used %d pairs" % meta["n_pairs_used"], flush=True)
        res[tag] = mom
        print(" %-4s done at %.1f s" % (tag, time.time() - t0), flush=True)
        del sums
    cells = sorted(res["old"], key=int)
    print("cell | fw_old | fw_flat | d(mean) MeV | var ratio")
    worst_t, worst_v, worst_f = 0.0, 0.0, 0.0
    for c in cells:
        a, b = res["old"][c], res["flat"][c]
        if a["n"] <= 0 or b["n"] <= 0:
            print(" %3s | empty in one of the two weightings (n_old %.0f, n_flat %.0f)"
                  % (c, a["n"], b["n"]))
            continue
        dm = (b["mean"] - a["mean"]) * 1000.0
        vr = b["var"] / a["var"]
        fr = b["fw"] / a["fw"] - 1.0
        worst_t = max(worst_t, abs(dm))
        worst_v = max(worst_v, abs(vr - 1.0))
        worst_f = max(worst_f, abs(fr))
        print(" %3s | %.4f | %.4f | %+7.2f | %.4f" % (c, a["fw"], b["fw"], dm, vr))
    print("worst |d mean| %.2f MeV ; worst |var ratio - 1| %.4f ; worst |fw - 1| %.4f"
          % (worst_t, worst_v, worst_f))
    print("S1 %s ; S2 %s ; S3 %s" % ("pass" if worst_t <= 2.5 else "FAIL",
                                     "pass" if worst_v <= 0.03 else "FAIL",
                                     "pass" if worst_f <= 0.01 else "FAIL"))
    json.dump({"stride": STRIDE, "cells": {c: {"old": res["old"][c], "flat": res["flat"][c]} for c in cells},
               "worst": {"d_mean_MeV": worst_t, "var_rel": worst_v, "fw_rel": worst_f}},
              open(OUT, "w"), indent=1, default=float)
    print("wrote", OUT, "at %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
