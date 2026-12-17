# -*- coding: utf-8 -*-
"""Why do the joint closure's c_g0 and kappa_g1 pulls sit 0.8-0.9 sigma off zero?

The closure (kjoint_toy.py, 200 toys) leaves two pull means off zero: c_g0 +0.82 and kappa_g1 -0.89, with
widths 1.38 and 1.31.  Three candidate mechanisms are already excluded by construction: refreezing the
whitening at the toy's own solution changes nothing (a run with the metric frozen at the truth gives the same
means and the push from the metric update is below 0.01 sigma), and the residual rows have zero mean at the
truth (diag_draw.py, 125 toys: every row mean <= 0.28 with SE 0.089).  What is left is the curvature of the
residual model, i.e. the standard O(1/N) bias of a nonlinear least-squares estimator:

    bias = -(J^T J)^-1 J^T E[r(theta_hat)],   E[r(theta_hat)] = (1/2) sum_ij V_ij r_,ij(theta)

with V the estimator covariance.  The Hessian contraction is evaluated without second derivatives: for
delta ~ N(0, V), E[r(theta + delta)] - r(theta) = (1/2) sum_ij V_ij r_,ij + O(delta^4), so the mean over
antithetic draws of r(theta + delta) - r(theta) IS the contraction.  Nothing is fitted here.

Predictions, written before the run:
  B1  predicted bias between +0.4 and +1.1 sigma for c_g0, and -1.2 to -0.5 for kappa_g1 (0.6).
  B2  predicted bias below 0.35 sigma in absolute value for the ten other parameters (0.65).
  B3  the sign pattern of all twelve matches the measured pull means (0.55).
  B4  the chi2 cost of the bias, bias^T (J^T J) bias / 2, is below 5 units (0.7).

usage: python -B kbias.py   (CPU; KBIAS_DRAWS default 800; writes kbias.json)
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

DRAWS = int(os.environ.get("KBIAS_DRAWS", "800"))
SEED = int(os.environ.get("KBIAS_SEED", "20261130"))
OUT = os.environ.get("KBIAS_OUT", "kbias.json")
MEAS = os.environ.get("KBIAS_MEAS", "kjoint_toy_stage.json")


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
    r0 = T.r_of(x, ctx)
    print("rows %d  chi2 at the truth %.3f  (%.1f s)" % (r0.size, float(r0 @ r0), time.time() - t0), flush=True)
    J = T.jac_of(x, ctx)
    print("jacobian %s  (%.1f s)" % (str(J.shape), time.time() - t0), flush=True)
    JTJ = J.T @ J
    V = np.linalg.inv(JTJ)
    sig = np.sqrt(np.maximum(np.diag(V), 1e-300))
    Lv = np.linalg.cholesky(V + 1e-14 * np.eye(V.shape[0]))
    rng = np.random.default_rng(SEED)
    acc = np.zeros(r0.size)
    npr = DRAWS // 2
    for i in range(npr):
        d = Lv @ rng.normal(size=V.shape[0])
        acc += T.r_of(x + d, ctx) + T.r_of(x - d, ctx) - 2.0 * r0
        if (i + 1) % 50 == 0:
            print("  draws %4d  %.1f s" % (2 * (i + 1), time.time() - t0), flush=True)
    b = 0.5 * acc / npr
    bias = -V @ (J.T @ b)
    meas = json.load(open(os.path.join(HERE, MEAS), encoding="utf-8"))
    names = list(KF.NAMES)
    pm = np.array(meas["pull_mean"], float)
    pred = bias[:12] / sig[:12]
    chi2_cost = 0.5 * float(bias @ JTJ @ bias)
    print("\n%-9s %8s %8s %8s" % ("name", "pred", "meas", "diff"))
    for k in range(12):
        print("%-9s %+8.2f %+8.2f %+8.2f" % (names[k], pred[k], pm[k], pred[k] - pm[k]))
    print("\nchi2 cost of the bias %.3f   bias norm %.3f sigma   max |pred| %.2f"
          % (chi2_cost, float(np.linalg.norm(pred)), float(np.abs(pred).max())))
    out = {"joint": T.JOINT, "draws": DRAWS, "seed": SEED, "names": names,
           "pred_theta": pred.tolist(), "meas_theta": pm.tolist(),
           "pred_abs_theta": bias[:12].tolist(), "sigma_theta": sig[:12].tolist(),
           "chi2_cost": chi2_cost, "row_contraction_norm": float(np.linalg.norm(b)),
           "predictions": {"B1": "c_g0 +0.4..+1.1 and kappa_g1 -1.2..-0.5", "B2": "others |pred| <= 0.35",
                           "B3": "sign pattern matches", "B4": "chi2 cost <= 5"}}
    json.dump(out, open(os.path.join(HERE, OUT), "w", encoding="utf-8"), indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()