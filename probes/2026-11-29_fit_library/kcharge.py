"""The charge row with the measured variance of the charge statistic instead of the constant Q2 = 0.01.

kfit.py hands `q2_m = Q2 = 0.01` to bg_like.window_cov as the per-pair variance of the charge statistic
qv = +-(1/pT_1 - 1/pT_2).  The constant came from the toy script bg_joint.py ("the entries' charge variance,
sd 0.1") and was never compared with the data.  In the window of Z cell 4 the data's mean square of qv is
1.159e-4 (773,743 pairs), so the charge row's error in the adopted likelihood is 9.3 times too wide there
(engineering report, chapter E14b.8 item 1; confirmed from background_layer/cache.npz on 2026-12-02).

This script measures what that does to the twelve numbers.  It changes no existing file: it wraps
bg_like.window_cov so that the model's charge variance is, per cell, the value that makes the mixture's charge
second moment equal to the one measured in the data's window (the background's part is the layer's own qb2):

    q2_data = sum(qv^2) / n  over the window's opposite-sign entries           (cache.npz)
    mixture:  q2(q2_m) = (N_w (q2_m + q_m^2) + B qb2) / n   is linear in q2_m   (bg_like.mixture_moments)
    q2_m    = the root of q2(q2_m) = q2_data, at the start point.

Everything else is kbase1.py: start kjoint.json's solution, window whiteners frozen at the start, prior once,
two passes, tolerance 1e-4, errors from the Jacobian at the pass-two solution.

Known answers, written before the run (2026-12-03):
  K0  with the wrapper switched off, chi2 after pass two is kbase1.json's 620.2158 to 1e-3 and theta agrees to
      1e-3 sigma: the script reproduces the adopted baseline;
  K1  the window found in cache.npz for each cell has the fit's own n_tot (exactly) and mean charge (to 1e-9);
  K2  with the wrapper returning 0.01 for every cell, the result is K0's to 1e-9 (the wrapper itself is neutral).
Predictions (probability):
  P1 (0.8)  at the start point the thirteen charge rows' sum of squares rises from below 10 to above 50;
  P2 (0.7)  sigma(d_g1) shrinks by a factor between 2 and 9; (0.6) sigma(d_g0) by between 1.2 and 3;
  P3 (0.6)  d_g1 moves by more than one old sigma; (0.7) a and kappa of both groups move by less than 0.5;
  P4 (0.6)  chi2 after pass two is between 630 and 820;
  P5 (0.5)  d_g0 goes from "partial" to "data"; (0.5) no other tier changes.
Check, reported and not judged:
  C1  refreezing the whiteners at the new solution and repeating moves theta by less than 0.1 new sigma.

usage: python -B kcharge.py     (writes kcharge.json; probe, sandbox; the baseline kbase1.json is not touched)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

import kbase1 as K1  # noqa: E402

KB, KF, RES = K1.KB, K1.KF, K1.RES
L = KF.L
ORIG = L.window_cov
TABLE = {}          # id(rec) -> the model's charge variance to use
MODE = {"on": False}


def wrapped(rec, N_m, m_m, v_m, q_m, k0, k1, m_res=None, q2_m=None, k2=0.0):
    if MODE["on"]:
        q2_m = TABLE[id(rec)]
    return ORIG(rec, N_m, m_m, v_m, q_m, k0, k1, m_res=m_res, q2_m=q2_m, k2=k2)


L.window_cov = wrapped


def measured(ctx, x):
    """Per cell: the window's measured mean square of qv, and the model variance q2_m that reproduces it."""
    cache = np.load(os.path.join(ROOT, "probes", "2026-11-29_background_layer", "cache.npz"))
    out = {}
    for res in RES:
        b = ctx[res]
        theta, Lr, per = KF.unpack(KB.block_par(x, res), res)
        fw, mean, var, chg, M = KF.model_moments(theta, res, b["base"], b["der"], b["S"])
        osr = cache["os_" + ("Z" if res == RES[0] else "J")]
        out[res] = []
        for k, c in enumerate(KF.CELLS[res]):
            rec, dat = b["recs"][k], b["data"][c]
            cnt, qv, qv2 = osr[k][0], osr[k][5], osr[k][6]
            nw = len(rec["xw"])
            hit = [i for i in range(cnt.size - nw + 1) if abs(cnt[i:i + nw].sum() - dat["n_tot"]) < 0.5]
            assert len(hit) == 1, (res, c, hit)
            i = hit[0]
            n = float(cnt[i:i + nw].sum())
            q1, q2d = float(qv[i:i + nw].sum() / n), float(qv2[i:i + nw].sum() / n)
            N_m, N_c, k0, k1 = per[c]
            args = (rec, fw[c] * N_m, mean[c], var[c], chg[c], k0, k1, KF.MRES[res])
            a = L.mixture_moments(*args, 0.0)[1]
            s = L.mixture_moments(*args, 1.0)[1] - a
            q2m = (q2d - a) / s
            out[res].append({"cell": int(c), "n": n, "mean_qv": q1, "mean_qv_fit": float(dat["mom"][2]),
                             "q2_data": q2d, "q2_model_var": float(q2m), "mixture_at_0": float(a),
                             "sd_row_measured": float(np.sqrt(max(q2d - q1 * q1, 0.0) / n)),
                             "sd_row_constant": float(np.sqrt(KF.Q2 / n)),
                             "ratio": float(np.sqrt(KF.Q2 / max(q2d - q1 * q1, 1e-300)))})
            TABLE[id(rec)] = float(q2m)
    return out


def charge_rows(ctx):
    """Indices of the charge rows in the joint residual vector (prior once: Z block carries the prior rows)."""
    idx, pos = [], 0
    for res in RES:
        cells = KF.CELLS[res]
        for k in range(len(cells)):
            nb = len(ctx[res]["recs"][k]["xc"])
            idx.append(pos + nb + 3)
            pos += nb + 5
        pos += (12 if res == RES[0] else 0) + len(cells)
    return idx


def run(mode_on, x0, const=None):
    ctx = K1.context(prior_once=True)
    TABLE.clear()
    MODE["on"] = False
    info = measured(ctx, x0)
    if const is not None:
        for k in list(TABLE):
            TABLE[k] = const
    MODE["on"] = mode_on
    KB.refreeze(x0, ctx)
    r0 = KB.r_of(x0, ctx)
    o = K1.two_pass(x0, ctx)
    r2 = KB.r_of(o["x2"], ctx)
    rows = charge_rows(ctx)
    assert r0.size == o["nrow"] and max(rows) < r0.size
    return ctx, info, o, {"start": r0[rows].tolist(), "solution": r2[rows].tolist(),
                          "chi2_start": float(r0 @ r0)}


def main():
    t0 = time.time()
    kj = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
    kb1 = json.load(open(os.path.join(HERE, "kbase1.json"), encoding="utf-8"))
    x0 = np.array(kj["par"], float)
    prior = np.array(KF.PRIOR, float)
    th0, sg0 = np.array(kb1["theta"]), np.array(kb1["sigma"][:12])

    _, info, oc, rc = run(False, x0)
    k0 = [oc["chi2_2"] - kb1["chi2_pass2"], float(np.max(np.abs(oc["x2"][:12] - th0) / sg0))]
    print("K0 control: chi2 %.6f (kbase1 %.6f, diff %+.2e), max |dtheta| %.2e sigma"
          % (oc["chi2_2"], kb1["chi2_pass2"], k0[0], k0[1]), flush=True)
    k1 = max(abs(v["mean_qv"] - v["mean_qv_fit"]) for r in RES for v in info[r])
    print("K1 windows found for all cells; max |mean qv - fit's| %.2e" % k1, flush=True)
    _, _, on, _ = run(True, x0, const=KF.Q2)
    k2 = [abs(on["chi2_2"] - oc["chi2_2"]), float(np.max(np.abs(on["x2"] - oc["x2"])))]
    print("K2 wrapper neutral: dchi2 %.2e, max |dx| %.2e" % tuple(k2), flush=True)
    for r in RES:
        for v in info[r]:
            print("  %s cell %2d  n %9.0f  <qv^2> %.4e  q2_m %.4e  sd row: measured %.3e, constant %.3e, ratio %.2f"
                  % (r, v["cell"], v["n"], v["q2_data"], v["q2_model_var"], v["sd_row_measured"],
                     v["sd_row_constant"], v["ratio"]), flush=True)

    ctx, _, om, rm = run(True, x0)
    th, sg = om["x2"][:12], om["sigma"][:12]
    print("charge rows, sum of squares: constant %.2f (start) %.2f (solution); measured %.2f (start) %.2f (solution)"
          % (sum(v * v for v in rc["start"]), sum(v * v for v in rc["solution"]),
             sum(v * v for v in rm["start"]), sum(v * v for v in rm["solution"])), flush=True)
    print("chi2 pass 1 %.4f, pass 2 %.4f (baseline %.4f, %+.4f); rows %d; iters %s"
          % (om["chi2_1"], om["chi2_2"], kb1["chi2_pass2"], om["chi2_2"] - kb1["chi2_pass2"], om["nrow"],
             om["iters"]), flush=True)
    tier = lambda r: "data" if r <= 0.316 else ("prior" if r >= 0.949 else "partial")
    move = (th - th0) / sg0
    rho, rho0 = sg / prior, sg0 / prior
    print("%-9s %13s %11s %7s %7s %-8s %-8s %8s %8s" % ("name", "theta", "sigma", "rho", "rho_old", "tier",
                                                       "tier_old", "move", "s/s_old"), flush=True)
    for k, nm in enumerate(KF.NAMES):
        print("%-9s %+13.6e %11.4e %7.3f %7.3f %-8s %-8s %+8.3f %8.3f"
              % (nm, th[k], sg[k], rho[k], rho0[k], tier(rho[k]), tier(rho0[k]), move[k], sg[k] / sg0[k]), flush=True)

    # C1: whiteners refrozen at the new solution
    cr = K1.context(prior_once=True)
    TABLE.clear()
    MODE["on"] = False
    measured(cr, om["x2"])
    MODE["on"] = True
    KB.refreeze(om["x2"], cr)
    orf = K1.two_pass(om["x2"], cr)
    c1 = (orf["x2"][:12] - th) / sg
    print("C1 refrozen: chi2 %.4f, max |move| %.4f new sigma, max |sigma ratio - 1| %.4f"
          % (orf["chi2_2"], np.abs(c1).max(), np.abs(orf["sigma"][:12] / sg - 1).max()), flush=True)

    out = {"names": list(KF.NAMES), "label": "probe, sandbox; the baseline kbase1.json is not changed",
           "Q2_constant": KF.Q2, "cells": info,
           "known_answers": {"K0_dchi2": k0[0], "K0_max_dtheta_sigma": k0[1], "K1_max_dmean_qv": k1,
                             "K2_dchi2": k2[0], "K2_max_dx": k2[1]},
           "charge_rows": {"constant": rc, "measured": rm},
           "chi2_pass1": om["chi2_1"], "chi2_pass2": om["chi2_2"], "chi2_baseline": kb1["chi2_pass2"],
           "nrow": om["nrow"], "ndf": om["ndf"], "iters": om["iters"],
           "theta": th.tolist(), "sigma": sg.tolist(), "rho": rho.tolist(), "tier": [tier(r) for r in rho],
           "baseline": {"theta": th0.tolist(), "sigma": sg0.tolist(), "rho": rho0.tolist(),
                        "tier": [tier(r) for r in rho0]},
           "move_over_old_sigma": move.tolist(), "sigma_ratio": (sg / sg0).tolist(), "par": om["x2"].tolist(),
           "cov_theta": np.asarray(om["cov"])[:12, :12].tolist(),
           "refrozen_check": {"chi2_pass2": orf["chi2_2"], "move_over_new_sigma": c1.tolist(),
                              "sigma_ratio": (orf["sigma"][:12] / sg).tolist(), "theta": orf["x2"][:12].tolist()}}
    json.dump(out, open(os.path.join(HERE, "kcharge.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kcharge.json  %.1f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
