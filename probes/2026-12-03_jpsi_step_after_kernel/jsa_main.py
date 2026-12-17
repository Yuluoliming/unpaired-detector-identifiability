# -*- coding: utf-8 -*-
"""J/psi trigger steps on the generator-level muon pT (as now) against the steps on the pT after the kernel.
Probe level, sandbox seeds (smoke 20261299, real 20261203); numbers are not to be quoted.

Question.  The data are cut on the RECONSTRUCTED muon pT (softer >= 8, harder >= 13 GeV).  The adopted model pool is
cut on the GENERATOR-level pT (kv5.weights_v5, line 55 and 63: weight zero below the steps) and nothing is cut after
the kernel (kbackend.model_cell_sums, g3fit3_gpu.chunk_entries).  This script builds a "loose" pool (generator-level
cut at 7.0 / 12.0 GeV; margin justified in resolution.py: the kernel's 68-percent half-width at 8 / 13 GeV is 1.0-1.9
percent, i.e. 0.08-0.15 / 0.14-0.25 GeV, with sd 1.5-2.4 percent, and the weight of pairs that start below 7 / 12 and
end above the steps is 2e-6 of the window weight at that edge, 2.6e-4 at 7.5 / 12.5) and evaluates, on the SAME rows
and the SAME smeared draws, at theta = 0:
  (a) generator cut:  weight times [gen softer >= 8 and gen harder >= 13]            (= the adopted construction)
  (b) kernel cut:     weight times [smeared softer >= 8 and smeared harder >= 13]
for two weightings below the steps (W1 tables clamped to the edge bin; W2 no muon-pT table factor: T1 = 1), see
jsa_common.weights_loose.  Rows from the lo files that have pT_onium < 20 GeV (only the lo files reach there) are
multiplied by (n_lo rho + n_hi) / (n_lo rho), rho = (9/20)^3, so that the pT^-4 sample is flat in the weight across 20
GeV; all rows above the steps have pT_onium > 20.8 and are not touched.

Known answers (written before any run):
  K1  restricted to the generator-level steps, (a) reproduces the adopted JPG2 pool's stored values
      (kpool_v5.json, "jpg2_all", 250 files, kernel seed 20261129): max |dmean| <= 0.05 MeV, max |dvar| <= 0.6
      percent, max |d fw| / fw <= 0.3 percent, in every one of the eight cells.  Same rows, different smear draws,
      so the line is the draw noise; the lines are mine (kpool_v5's own halves differ by 0.034 MeV / 0.36 percent,
      which is a row-subset noise, larger than draw noise).  Needs all 250 files; with a subset only reported.
  K2  smear switched off (smeared pT = generator pT): (b) minus (a) is zero in every sum: |relative difference| <=
      1e-12 (GPU sums are not bit-reproducible; index_add_ order).  Run on 5 hi + 2 lo files with the real seed.

Predictions (probabilities):
  P1  (b) - (a) mean is positive in all eight cells (rows that fall below the steps after smearing are pulled to lower
      mass; rows that rise above are pulled to higher mass), W1 and W2.  0.6.
  P2  |d mean| in the four ipt 2 cells (2, 7, 12, 17; pair pT 8-15) is between 0.1 and 1.5 MeV, and below 0.3 MeV in the
      four ipt 3 cells (3, 8, 13, 18; pair pT 15-40).  0.5.
  P3  every |d mean| is below the mean floor 2.67 MeV, W1 and W2.  0.8.  Exceeds the data's statistical error of the
      mean (0.06-0.29 MeV) in at least two cells.  0.6.
  P4  |d var| is between 0.3 and 5 percent in the ipt 2 cells and below 1 percent in the ipt 3 cells.  0.4.
  P5  window share: |d fw / fw| <= 3 percent in every cell, W1; the sign is the same in all eight cells.  0.5.
  P6  W1 against W2 for (b) - (a): the two differ by less than 35 percent of the (b) - (a) value in mean and in variance
      (W2 weights below the steps are about 1/0.8 of W1's, T1 ~ 0.8 near the steps), per cell.  0.6.
  P7  trimming the margin rows with pT_onium < 20 changes (b) - (a) in mean by less than 10 percent of itself.  0.7.
  P8  step 5 (offsets in mean and variance, J/psi refit, W1): every one of the twelve parameters moves by less than 0.3
      of its statistical error.  0.5.

usage: python -B jsa_main.py     env: JSA_MODE=smoke|real  JSA_NHI  JSA_NLO  JSA_SMEAR_OFF=1 (K2)
"""
import json
import os
import sys
import time

import numpy as np

import jsa_common as C
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODE = os.environ.get("JSA_MODE", "smoke")
N_HI = int(os.environ.get("JSA_NHI", "3"))
N_LO = int(os.environ.get("JSA_NLO", "2"))
SMEAR = os.environ.get("JSA_SMEAR_OFF", "0") != "1"
SEED = int(os.environ.get("JSA_SEED", {"smoke": 20261299, "real": 20261203}[MODE]))
CUT = (7.0, 12.0)
OUT = os.environ.get("JSA_OUT", os.path.join(HERE, "jsa_%s%s.json" % (MODE, "" if SMEAR else "_k2")))
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)


def specs():
    f = torch.float64
    ga = lambda c: (c["lo_g"] >= C.STEP_LO) & (c["hi_g"] >= C.STEP_HI)
    ra = lambda c: (c["lo_r"] >= C.STEP_LO) & (c["hi_r"] >= C.STEP_HI)
    ge20 = lambda c: c["pto"] >= 20.0
    return {
        "a": lambda c: c["w1"] * ga(c).to(f),
        "a_W2": lambda c: c["w2"] * ga(c).to(f),
        "b_W1": lambda c: c["w1"] * ra(c).to(f),
        "b_W2": lambda c: c["w2"] * ra(c).to(f),
        "in_W1": lambda c: c["w1"] * (ra(c) & ~ga(c)).to(f),
        "in_W2": lambda c: c["w2"] * (ra(c) & ~ga(c)).to(f),
        "out": lambda c: c["w1"] * (ga(c) & ~ra(c)).to(f),
        "a_trim": lambda c: c["w1"] * (ga(c) & ge20(c)).to(f),
        "b_W1_trim": lambda c: c["w1"] * (ra(c) & ge20(c)).to(f),
        "b_W2_trim": lambda c: c["w2"] * (ra(c) & ge20(c)).to(f),
    }


def main():
    t0 = time.time()
    rec5 = np.load(C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    hi, lo = C.files(N_HI, N_LO)
    mult = (len(lo) * C.RHO + len(hi)) / (len(lo) * C.RHO) if lo else 1.0
    print("mode %s seed %d smear %s : %d hi + %d lo files, margin multiplier %.3f" % (MODE, SEED, SMEAR, len(hi), len(lo), mult), flush=True)
    tot = {}
    nrows = 0
    stat = {"rows": 0, "above_gen": 0, "margin_rows_pto_lt20": 0}
    for i, (path, is_lo) in enumerate([(p, False) for p in hi] + [(p, True) for p in lo]):
        r = C.load_loose(path, rec5, CUT)
        if r is None:
            continue
        pool, w1, w2, pto = r
        if is_lo:
            m = pto < 20.0
            w1 = np.where(m, w1 * mult, w1)
            w2 = np.where(m, w2 * mult, w2)
            stat["margin_rows_pto_lt20"] += int(m.sum())
        nrows += pool["n"]
        part = C.kernel_pass(pool, {"w1": w1, "w2": w2, "pto": pto}, specs(), SEED, smear=SMEAR)
        C.add_into(tot, part)
        if (i + 1) % 25 == 0:
            print("%3d files %.1f M rows %.0f s" % (i + 1, nrows / 1e6, time.time() - t0), flush=True)
    stat["rows"] = nrows
    mom = {k: C.moments({c: tot[k][c] for c in CELLS}) for k in tot}
    res = {"mode": MODE, "seed": SEED, "smear": SMEAR, "cut": list(CUT), "n_hi": len(hi), "n_lo": len(lo),
           "multiplier": mult, "stat": stat, "wall_s": time.time() - t0,
           "sums": {k: {str(c): tot[k][c] for c in CELLS} for k in tot},
           "moments": {k: {str(c): {kk: float(vv) for kk, vv in mom[k][c].items()} for c in CELLS} for k in mom}}
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print("rows %d, wrote %s, %.0f s" % (nrows, OUT, time.time() - t0))
    a, b1, b2 = mom["a"], mom["b_W1"], mom["b_W2"]
    print("cell | fw(a)   dfw/fw W1 W2 % | dmean MeV W1 W2 | dvar % W1 W2 | dq W1")
    for c in CELLS:
        print("%3d | %.4f %+7.3f %+7.3f | %+7.3f %+7.3f | %+7.3f %+7.3f | %+.2e" % (
            c, a[c]["fw"], 100 * (b1[c]["fw"] / a[c]["fw"] - 1), 100 * (b2[c]["fw"] / a[c]["fw"] - 1),
            1e3 * (b1[c]["mean"] - a[c]["mean"]), 1e3 * (b2[c]["mean"] - a[c]["mean"]),
            100 * (b1[c]["var"] / a[c]["var"] - 1), 100 * (b2[c]["var"] / a[c]["var"] - 1),
            b1[c]["q"] - a[c]["q"]))
    if not SMEAR:
        worst = 0.0
        for c in CELLS:
            for j in C.SUMS:
                x, y = tot["a"][c][j], tot["b_W1"][c][j]
                worst = max(worst, abs(x - y) / max(abs(x), 1e-300) if abs(x) > 0 else abs(y))
        print("K2: worst relative difference of any sum (b_W1 vs a) = %.3e" % worst)
        res["K2_worst_relative"] = worst
        json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
