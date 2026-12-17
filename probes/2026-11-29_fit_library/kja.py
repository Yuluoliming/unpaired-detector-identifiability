# -*- coding: utf-8 -*-
"""Where does the joint closure's 0.85 sigma bias come from?  Split the mean first step in two.

The first Gauss-Newton step from the truth is step = -(J^T J)^-1 J^T r, and the toy runs show its mean is
already the final mean (+0.83 for c_g0, -0.89 for kappa_g1).  If J did not depend on the drawn data, that
mean would equal -(J^T J)^-1 J^T E[r], which kdraw.py measures as +0.35 and -0.38 -- 0.47 short.  But J does
depend on the data: the control-bin sd is sqrt(max(dc,1) + (k sw)^2 sc), i.e. the observed count sits in the
denominator (Neyman).  So the step is -V(y) J(y)^T r(y) and its mean has a covariance term between the weight
matrix and the score:

    E[step] = -E[V(y) J(y)^T r(y)]  =  -V0 E[J^T r]  +  [ -cov( V(y), J(y)^T r(y) ) ]

This script draws toys, never fits, and reports both terms, plus the same fixed-V prediction with the prior
rows (MAP shrinkage) and the tail rows (t = N_c/N_m) zeroed, so the pieces are separable.

Predictions, written before the run:
  E1  the covariance term is positive for c_g0 and about +0.4 to +0.6 sigma (0.6).
  E2  the covariance term is negative for kappa_g1 and about -0.4 to -0.6 sigma (0.6).
  E3  zeroing the prior rows removes about +0.20 to +0.45 sigma from the c_g0 prediction (0.6).
  E4  with both prior and tail rows zeroed the fixed-V prediction for c_g0 is below 0.25 sigma (0.55).

usage: python -B kja.py   (CPU; KJA_TOYS default 200; writes kja.json)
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

TOYS = int(os.environ.get("KJA_TOYS", "200"))
SEED = int(os.environ.get("KJA_SEED", "20261130"))
OUT = os.environ.get("KJA_OUT", "kja.json")


def prior_rows(ctx):
    """Indices of the 24 prior rows and the 13 tail rows in the joint residual vector."""
    npri, ntail = [], []
    off = 0
    for res in T.RES:
        b = ctx[res]
        nc = len(T.KF.CELLS[res])
        for k in range(nc):
            ntail.append(off + sum(int(np.asarray(r["xc"], float).size) + 5 for r in b["recs"][:k]) +
                         int(np.asarray(b["recs"][k]["xc"], float).size) + 4)
        off += int(b["nrow"])
    off = 0
    for res in T.RES:
        b = ctx[res]
        npri += [off + int(b["nrow"]) - len(T.KF.CELLS[res]) - 12 + k for k in range(12)]
        off += int(b["nrow"])
    return np.array(npri, int), np.array(ntail, int)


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
    ipri, itail = prior_rows(ctx)
    J0 = T.jac_of(x, ctx)
    V0 = np.linalg.inv(J0.T @ J0)
    sig = np.sqrt(np.maximum(np.diag(V0), 1e-300))
    rng = np.random.default_rng(SEED)
    n = T.r_of(x, ctx).size
    acc_r = np.zeros(n)
    acc_s = np.zeros(64)
    acc_jtr = np.zeros(64)
    acc_vjtr = np.zeros(64)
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
        Jy = T.jac_of(x, ctx)
        jtr = Jy.T @ r
        Vy = np.linalg.inv(Jy.T @ Jy)
        acc_r += r
        acc_jtr += jtr
        acc_vjtr += Vy @ jtr
        acc_s += np.linalg.lstsq(Jy, -r, rcond=None)[0]
        if (it + 1) % 50 == 0:
            print("  toys %3d  %.1f s" % (it + 1, time.time() - t0), flush=True)
    rbar = acc_r / TOYS
    jtr_bar = acc_jtr / TOYS
    vjtr_bar = acc_vjtr / TOYS
    step_bar = acc_s / TOYS
    fixed = -(V0 @ jtr_bar)[:12] / sig[:12]
    stepp = step_bar[:12] / sig[:12]
    cov_term = stepp - fixed
    r_nopri = rbar.copy()
    r_nopri[ipri] = 0.0
    r_notail = rbar.copy()
    r_notail[itail] = 0.0
    r_neither = rbar.copy()
    r_neither[ipri] = 0.0
    r_neither[itail] = 0.0
    f_nopri = -(V0 @ (J0.T @ r_nopri))[:12] / sig[:12]
    f_notail = -(V0 @ (J0.T @ r_notail))[:12] / sig[:12]
    f_neither = -(V0 @ (J0.T @ r_neither))[:12] / sig[:12]
    f_all = -(V0 @ (J0.T @ rbar))[:12] / sig[:12]
    r_det = np.zeros(n)
    r_det[ipri] = np.tile(x[:12] / KF.PRIOR, 2)
    it = 0
    for res in T.RES:
        b = ctx[res]
        theta_r, Lr, per = KF.unpack(T.block_par(x, res), res)
        for c in KF.CELLS[res]:
            N_m, N_c = per[c][0], per[c][1]
            sig_t = max(KF.L.TAIL_SIGMA * b["N_m0"][c], 1.0)
            r_det[itail[it]] = (N_c - N_m) / sig_t
            it += 1
    f_det = -(V0 @ (J0.T @ r_det))[:12] / sig[:12]
    g_prior = np.zeros(64)
    g_prior[:12] = 2.0 * x[:12] / np.array(KF.PRIOR, float) ** 2
    prior_term = -(V0 @ g_prior)[:12] / sig[:12]
    meas = json.load(open(os.path.join(HERE, "kjoint_toy_stage.json"), encoding="utf-8"))
    pm = np.array(meas["pull_mean"], float)
    names = list(KF.NAMES)
    print("\n%-9s %7s %7s %7s | %7s %7s %7s %7s %7s" %
          ("name", "meas", "meanstep", "fixed", "determ", "no pri", "no tail", "neither", "cov-term"))
    for k in range(12):
        print("%-9s %+7.2f %+7.2f %+7.2f | %+7.2f %+7.2f %+7.2f %+7.2f %+7.2f" %
              (names[k], pm[k], stepp[k], fixed[k], f_det[k], f_nopri[k], f_notail[k], f_neither[k], cov_term[k]))
    out = {"toys": TOYS, "seed": SEED, "names": names, "meas": pm.tolist(),
           "mean_first_step": stepp.tolist(), "fixed_pred": fixed.tolist(),
           "fixed_no_prior": f_nopri.tolist(), "fixed_no_tail": f_notail.tolist(),
           "fixed_neither": f_neither.tolist(), "fixed_deterministic": f_det.tolist(), "cov_term": cov_term.tolist(),
           "prior_term": prior_term.tolist(),
           "row_mean": rbar.tolist(), "row_deterministic": r_det.tolist(),
           "prior_rows": ipri.tolist(), "tail_rows": itail.tolist(),
           "predictions": {"E1": "cov term +0.4..+0.6 for c_g0", "E2": "cov term -0.4..-0.6 for kappa_g1",
                           "E3": "priors carry +0.20..+0.45 of c_g0", "E4": "neither below 0.25 for c_g0"}}
    json.dump(out, open(os.path.join(HERE, OUT), "w", encoding="utf-8"), indent=1)
    print("\nwrote", OUT, flush=True)


if __name__ == "__main__":
    main()