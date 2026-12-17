# -*- coding: utf-8 -*-
"""Is the joint closure's 0.8 sigma c_g0 pull a bias in the DRAW rather than in the estimator?

Three mechanisms are already excluded: the refreeze (the metric frozen at the truth gives the same means and
the push from the metric update is below 0.01 sigma), the curvature of the model (kbias.py: the second-order
contraction predicts 0.04 sigma at most, i.e. nothing), and prior shrinkage (at theta = 0 the two means are
still +0.58 and -0.62).  What is left is a small bias in the expectation of the drawn residual vector,
amplified through the estimator:

    bias = -(J^T J)^-1 J^T E[r],   with E[r] the mean residual vector at the truth over toys.

diag_draw.py saw row means up to 0.28 with 125 toys (SE 0.089), so a few rows are off by about 0.1 to 0.3.
This script draws many more toys and never fits: it accumulates E[r], applies -V J^T and asks whether that
reproduces the measured pull means.  It also names the rows that carry the prediction.

Predictions, written before the run:
  D1  the predicted bias is at least 0.5 sigma in absolute value for c_g0 and for kappa_g1 (0.6).
  D2  the sign pattern over the twelve matches the measured pull means (0.65).
  D3  the predictions for the other ten parameters are below 0.35 sigma (0.5).
  D4  the row means that carry the prediction are control bins, not window or prior rows (0.55).

usage: python -B kdraw.py   (CPU; KDRAW_TOYS default 2000; writes kdraw.json)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import kjoint_toy as T

TOYS = int(os.environ.get("KDRAW_TOYS", "2000"))
SEED = int(os.environ.get("KDRAW_SEED", "20261130"))
OUT = os.environ.get("KDRAW_OUT", "kdraw.json")
MEAS = os.environ.get("KDRAW_MEAS", "kjoint_toy_stage.json")


def row_labels(ctx):
    """Name every residual row: control bins, the four window rows, the tail row, then priors and deltas."""
    lab = []
    for res in T.RES:
        b = ctx[res]
        for c, rec in zip(T.KF.CELLS[res], b["recs"]):
            nb = int(np.asarray(rec["xc"], float).size)
            for k in range(nb):
                lab.append("%s c%-2d ctrl %2d" % (res, c, k))
            for nm in ("n", "mean", "var", "chg"):
                lab.append("%s c%-2d win %s" % (res, c, nm))
            lab.append("%s c%-2d tail" % (res, c))
        lab += ["%s prior %d" % (res, k) for k in range(12)]
        lab += ["%s delta %d" % (res, k) for k in range(len(T.KF.CELLS[res]))]
    return lab


def main():
    t0 = time.time()
    os.environ["KF_J_MODEL"] = T.MODEL_J
    import kfit as KF
    T.KF = KF
    KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    ref = json.load(open(os.path.join(HERE, T.JOINT), encoding="utf-8"))
    x = np.array(ref["par"], float)
    ctx = {r: T.setup(r) for r in T.RES}
    ctx["sig_delta"] = None
    for res in T.RES:
        b = ctx[res]
        b["C4"] = KF.whiteners(T.block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])
        b["nrow"] = int(KF.residuals(T.block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                    b["N_m0"], b["C4"], None).size)
    J = T.jac_of(x, ctx)
    V = np.linalg.inv(J.T @ J)
    sig = np.sqrt(np.maximum(np.diag(V), 1e-300))
    lab = row_labels(ctx)
    r0 = T.r_of(x, ctx)
    keep = {res: {c: {k: (np.array(v, float).copy() if hasattr(v, "__len__") else v) for k, v in d.items()}
                  for c, d in ctx[res]["data"].items()} for res in T.RES}
    rng = np.random.default_rng(SEED)
    acc = np.zeros(r0.size)
    acc2 = np.zeros(r0.size)
    half = TOYS // 2
    for it in range(TOYS):
        for res in T.RES:
            b = ctx[res]
            dd = T.toy_draw(b, res, rng, T.block_par(x, res))
            for c, d in dd.items():
                d0 = b["data"][c]
                d0["n_tot"] = float(d["n_tot"])
                d0["mom"] = np.array(d["mom"], float)
                d0["dc"] = np.array(d["dc"], float)
        r = T.r_of(x, ctx)
        acc += r
        if it < half:
            acc2 += r
        if (it + 1) % 500 == 0:
            print("  toys %4d  %.1f s" % (it + 1, time.time() - t0), flush=True)
    rbar = acc / TOYS
    rbar_h1 = acc2 / half
    pred = -(V @ (J.T @ rbar))[:12] / sig[:12]
    pred_h = -(V @ (J.T @ rbar_h1))[:12] / sig[:12]
    meas = json.load(open(os.path.join(HERE, MEAS), encoding="utf-8"))
    pm = np.array(meas["pull_mean"], float)
    names = list(KF.NAMES)
    print("\nrows %d   toys %d   mean |r| %.4f   max |r| %.3f" % (r0.size, TOYS, float(np.abs(rbar).mean()),
                                                                float(np.abs(rbar).max())), flush=True)
    print("\n%-9s %8s %8s %8s %8s" % ("name", "pred", "first50%", "meas", "diff"))
    for k in range(12):
        print("%-9s %+8.2f %+8.2f %+8.2f %+8.2f" % (names[k], pred[k], pred_h[k], pm[k], pred[k] - pm[k]))
    print("\nmax |row mean| %.3f  (SE %.3f)" % (float(np.abs(rbar).max()), 1.0 / np.sqrt(TOYS)))
    for k in (2, 7):
        w = -(V @ J.T)[k]
        contrib = w * rbar
        idx = np.argsort(-np.abs(contrib))[:8]
        print("\nrows carrying the %s prediction (sum %.5f = %.2f sigma):" % (names[k], contrib.sum(), pred[k]))
        for i in idx:
            print("   %-18s rmean %+7.3f  weight %+8.5f  contrib %+9.6f" % (lab[i], rbar[i], w[i], contrib[i]))
    out = {"joint": T.JOINT, "toys": TOYS, "seed": SEED, "names": names,
           "pred_theta": pred.tolist(), "pred_theta_first_half": pred_h.tolist(), "meas_theta": pm.tolist(),
           "row_mean": rbar.tolist(), "sigma_theta": sig.tolist(),
           "max_abs_row_mean": float(np.abs(rbar).max()), "rbar_se": float(1.0 / np.sqrt(TOYS)),
           "labels": lab,
           "predictions": {"D1": "|pred| >= 0.5 for c_g0 and kappa_g1", "D2": "sign pattern matches",
                           "D3": "other ten |pred| <= 0.35", "D4": "the carrying rows are control bins"}}
    json.dump(out, open(os.path.join(HERE, OUT), "w", encoding="utf-8"), indent=1)
    print("\nwrote", OUT, flush=True)


if __name__ == "__main__":
    main()