# -*- coding: utf-8 -*-
"""FITREV1: the input kit and the reference answers for a second implementation of the joint fit.

What is reviewed: the path from the per-cell arrays to the twelve numbers of the data-stage baseline
(kbase.json): the residual vector, its Jacobian, the two-pass Gauss-Newton fit and the covariance.
What is handed over as input, and is therefore NOT reviewed here: the kernel's window moments and their
twelve derivatives, the layer's arrays, the data's four numbers, and the window whiteners (the Cholesky
factors of bg_like.window_cov at the start point with the mean floor added; BGREV2 covered window_cov).

Two configurations are produced, because one of them is a decision that is still open (2026-12-02):
  P2  the twelve prior rows appear in both resonance blocks (what kbase.py does);
  P1  the twelve prior rows appear once (the frozen text, section 6.3).

Written before the run:
  K1  the P2 reference reproduces kbase.json: chi2 615.9705 and 623.9895 to 1e-6, theta to 1e-6 sigma;
  K2  the kit alone (literal.py, which imports nothing from the fit library) reproduces this reference;
  Q1  under P1 the two eps errors grow by 1.35 to 1.45 and no other error by more than 1.35 (the algebra
      on kbase's covariance gave 1.39, 1.40 and at most 1.31);
  Q2  under P1 the pass-two chi2 is lower than under P2 by 1 to 4 (twelve rows with a total of 3.7 leave).

usage: python -B make_kit.py   (writes task_book/FITREV1_payload/fit_inputs.npz, start.json, and
                                reference.npz + reference.json next to this file)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FITLIB = os.path.join(ROOT, "probes", "2026-11-29_fit_library")
PAYLOAD = os.path.join(ROOT, "task_book", "FITREV1_payload")
sys.path.insert(0, FITLIB)
sys.stdout.reconfigure(encoding="utf-8")

import kbase as KB          # sets KF_J_MODEL and the measured mean floors, as the baseline run did
KF = KB.KF
RES = KB.RES
WIN_KEYS = ("xw", "sw", "mu_b", "v_b", "q_b")
CTRL_KEYS = ("xc", "dc", "fc", "sc")
TOL_ADOPTED = 1e-2
TOL_TIGHT = 1e-4


def prior_mask(ctx, copies):
    """Row mask of the joint residual vector: with one copy the J/psi block's twelve prior rows are dropped."""
    keep = []
    for res in RES:
        ncell = len(KF.CELLS[res])
        n = sum(r["dc"].size + 5 for r in ctx[res]["recs"]) + 12 + ncell
        m = np.ones(n, bool)
        if copies == 1 and res == "J":
            m[n - ncell - 12:n - ncell] = False
        keep.append(m)
    return np.concatenate(keep)


def r_of(x, ctx, mask):
    return KB.r_of(x, ctx)[mask]


def steps(x):
    st = np.zeros(x.size)
    st[:12] = 1e-3 * np.array(KF.PRIOR, float)
    for res in RES:
        st[KB.SL[res]] = KF.steps_of(KB.block_par(x, res), res)[12:]
    return st


def jac_of(x, ctx, mask):
    st = steps(x)
    J = np.zeros((int(mask.sum()), x.size))
    for j in range(x.size):
        pp, pm = x.copy(), x.copy()
        pp[j] += st[j]
        pm[j] -= st[j]
        J[:, j] = (r_of(pp, ctx, mask) - r_of(pm, ctx, mask)) / (2 * st[j])
    return J


def gn(x0, ctx, mask, tol, iters=40):
    x = np.array(x0, float)
    moves = []
    for it in range(iters):
        r0 = r_of(x, ctx, mask)
        J = jac_of(x, ctx, mask)
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        cov = KF.scaled_cov(J.T @ J)
        x = x + d
        moves.append(float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300)))))
        if moves[-1] < tol:
            break
    return x, moves


def two_pass(x0, ctx, mask, tol):
    ctx["sd"] = None
    x1, mv1 = gn(x0, ctx, mask, tol)
    r1 = r_of(x1, ctx, mask)
    sd = KB.sd_of(x1, ctx)
    ctx["sd"] = sd
    x2, mv2 = gn(x1, ctx, mask, tol)
    r2 = r_of(x2, ctx, mask)
    J2 = jac_of(x2, ctx, mask)
    cov = KF.scaled_cov(J2.T @ J2)
    ctx["sd"] = None
    return {"x1": x1, "chi2_1": float(r1 @ r1), "moves_1": mv1, "x2": x2, "chi2_2": float(r2 @ r2),
            "moves_2": mv2, "sigma": np.sqrt(np.diag(cov)), "cov_theta": cov[:12, :12],
            "sd": np.concatenate([np.concatenate(sd[r]) for r in RES]), "r2": r2}


def main():
    t0 = time.time()
    os.makedirs(PAYLOAD, exist_ok=True)
    kj = json.load(open(os.path.join(FITLIB, "kjoint.json"), encoding="utf-8"))
    kb = json.load(open(os.path.join(FITLIB, "kbase.json"), encoding="utf-8"))
    x0 = np.array(kj["par"], float)
    ctx = {r: KB.setup(r) for r in RES}
    ctx["sd"] = None
    KB.refreeze(x0, ctx)

    # ---- the kit -------------------------------------------------------------------------------------
    kit = {"prior": np.array(KF.PRIOR, float), "x0": x0}
    for res in RES:
        b = ctx[res]
        for k, c in enumerate(KF.CELLS[res]):
            rec, p = b["recs"][k], "%s_%d_" % (res, c)
            for key in CTRL_KEYS + WIN_KEYS:
                kit[p + key] = np.asarray(rec[key], float)
            kit[p + "data4"] = np.array([b["data"][c]["n_tot"]] + list(b["data"][c]["mom"]), float)
            kit[p + "base4"] = np.array([b["base"][c][q] for q in ("fw", "mean", "var", "charge")], float)
            kit[p + "der"] = np.array([[b["der"][c][j][q] for q in ("fw", "mean", "var", "charge")]
                                       for j in range(12)], float)
            kit[p + "S"] = np.array(b["S"][c], float)
            kit[p + "N_m0"] = np.array(b["N_m0"][c], float)
            kit[p + "Lh"] = np.asarray(b["C4"][k], float)
    # the test point: every parameter moved by a fixed, sign-alternating amount
    xt = x0.copy()
    sgn = np.where(np.arange(x0.size) % 2 == 0, 1.0, -1.0)
    xt[:12] += 0.4 * sgn[:12] * np.array(KF.PRIOR, float)
    for res in RES:
        sl = np.array(KB.SL[res])
        xt[sl[0::4]] *= 1.0 + 0.003 * sgn[sl[0::4]]
        xt[sl[1::4]] *= 1.0 + 0.010 * sgn[sl[1::4]]
        xt[sl[2::4]] *= 1.0 + 0.020 * sgn[sl[2::4]]
        xt[sl[3::4]] += 0.05 * sgn[sl[3::4]] * np.maximum(np.abs(xt[sl[3::4]]), 1e-3)
    kit["x_test"] = xt
    np.savez(os.path.join(PAYLOAD, "fit_inputs.npz"), **kit)
    start = {"resonances": list(RES), "cells": {r: list(KF.CELLS[r]) for r in RES},
             "m_res": {r: KF.MRES[r] for r in RES}, "sig_delta": dict(KF.SIG_DELTA),
             "tail_sigma": float(KB.KF.L.TAIL_SIGMA), "names": list(KF.NAMES),
             "n_ctrl": {r: [int(x["dc"].size) for x in ctx[r]["recs"]] for r in RES},
             "layout": "x = [theta 12 | Z cells in order, 4 each: N_m, N_c, k0, k1 | J cells in order, 4 each]"}
    json.dump(start, open(os.path.join(PAYLOAD, "start.json"), "w", encoding="utf-8"), indent=1)

    # ---- the reference -------------------------------------------------------------------------------
    ref, summ = {}, {}
    m2 = prior_mask(ctx, 2)
    ref["r_x0"] = r_of(x0, ctx, m2)
    ref["r_xt"] = r_of(xt, ctx, m2)
    ref["J_x0"] = jac_of(x0, ctx, m2)
    for copies in (2, 1):
        mask = prior_mask(ctx, copies)
        for tag, tol in (("adopted", TOL_ADOPTED), ("tight", TOL_TIGHT)):
            o = two_pass(x0, ctx, mask, tol)
            key = "P%d_%s_" % (copies, tag)
            for q in ("x1", "x2", "sigma", "cov_theta", "sd", "r2"):
                ref[key + q] = o[q]
            ref[key + "chi2"] = np.array([o["chi2_1"], o["chi2_2"]])
            ref[key + "iters"] = np.array([len(o["moves_1"]), len(o["moves_2"])], float)
            summ[key] = {"chi2": [o["chi2_1"], o["chi2_2"]], "moves_1": o["moves_1"], "moves_2": o["moves_2"],
                         "nrow": int(mask.sum()), "theta": o["x2"][:12].tolist(),
                         "sigma_theta": o["sigma"][:12].tolist()}
            print("%s chi2 %.6f %.6f  iters %d %d  last moves %.2e %.2e  nrow %d"
                  % (key, o["chi2_1"], o["chi2_2"], len(o["moves_1"]), len(o["moves_2"]),
                     o["moves_1"][-1], o["moves_2"][-1], int(mask.sum())), flush=True)
            print("   moves_1", ["%.1e" % v for v in o["moves_1"]], " moves_2", ["%.1e" % v for v in o["moves_2"]])
    # K1 against kbase.json
    a = summ["P2_adopted_"]
    sig = np.array(kb["sigma"][:12])
    k1 = {"dchi2_pass1": a["chi2"][0] - kb["chi2_pass1"], "dchi2_pass2": a["chi2"][1] - kb["chi2_pass2"],
          "max_dtheta_sigma": float(np.max(np.abs(np.array(a["theta"]) - np.array(kb["theta"])) / sig)),
          "max_dsigma_rel": float(np.max(np.abs(np.array(a["sigma_theta"]) / sig - 1)))}
    print("K1", k1)
    # tight against adopted, and P1 against P2
    for copies in (2, 1):
        A, T = summ["P%d_adopted_" % copies], summ["P%d_tight_" % copies]
        print("P%d tight - adopted: max dtheta %.2e sigma, dchi2 %.2e"
              % (copies, np.max(np.abs(np.array(T["theta"]) - np.array(A["theta"])) / np.array(T["sigma_theta"])),
                 T["chi2"][1] - A["chi2"][1]))
    P2, P1 = summ["P2_tight_"], summ["P1_tight_"]
    s2, s1 = np.array(P2["sigma_theta"]), np.array(P1["sigma_theta"])
    pr = np.array(KF.PRIOR, float)
    print("%-9s %12s %12s %8s %8s %8s %8s" % ("name", "theta_P2", "theta_P1", "move/s2", "s1/s2", "s2/prior", "s1/prior"))
    for k, nm in enumerate(KF.NAMES):
        print("%-9s %+12.5e %+12.5e %+8.3f %8.3f %8.3f %8.3f"
              % (nm, P2["theta"][k], P1["theta"][k], (P1["theta"][k] - P2["theta"][k]) / s2[k], s1[k] / s2[k],
                 s2[k] / pr[k], s1[k] / pr[k]))
    summ["K1"] = k1
    summ["P1_vs_P2"] = {"move_over_sigma_P2": ((np.array(P1["theta"]) - np.array(P2["theta"])) / s2).tolist(),
                        "sigma_ratio": (s1 / s2).tolist(), "sigma_over_prior_P2": (s2 / pr).tolist(),
                        "sigma_over_prior_P1": (s1 / pr).tolist(),
                        "dchi2_pass2": P1["chi2"][1] - P2["chi2"][1]}
    np.savez(os.path.join(HERE, "reference.npz"), **ref)
    json.dump(summ, open(os.path.join(HERE, "reference.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kit and reference  %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
