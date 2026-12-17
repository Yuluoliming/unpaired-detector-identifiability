# -*- coding: utf-8 -*-
"""Both model tables expanded at the fitted point theta_ref instead of at theta = 0 (probe level, sandbox seeds;
numbers not to be quoted).  Written 2026-12-03 BEFORE the runs.  This script is the J/psi script jtc_build.py of the earlier directory with
three changes: every theta of the pass is theta_ref + (the old offset) (theta0 = the pass AT theta_ref, d = central
differences AROUND theta_ref with the same h = 1 percent of the prior and half / double steps, the same common random
numbers and seed protocol); `theta_ref` is a top-level key of the outputs; and six exact passes at theta_ref + delta
(kappa_g0 -0.011, +0.011; kappa_g1 -0.010, +0.010; a_g0 +1.5e-4; eps_g0 +2.4e-3) are compared with base + d x delta
(linearity.json).  The known-answer blocks of the old script that compared with the adopted tables (theta = 0 protocols)
are removed; the comparisons "new minus adopted" in the extras are now at theta_ref and are not the old ones.
theta_ref = [8.907720e-04, 1.431623e-01, -2.656586e-03, 2.719059e-04, 1.664424e-04, -1.361674e-03, 1.187071e-03,
 1.482207e-01, 6.100193e-03, 4.302233e-03, 5.587114e-05, -2.701891e-03].

Known answers (lines written before running):
 T1  J/psi: the base numbers at theta_ref equal the exact unbinned window sums of ../2026-12-03_jpsi_model_histograms/
     jmh_hist.json out.theta_A (fw, mean, variance, charge, n), relative 1e-9 (charge: 1e-9 absolute).  Same pool, same
     draws, same theta.  Probability 0.9.
 T2  J/psi: old theta-0 base minus the new table's linear prediction at theta = 0 (base(ref) + d x (0 - ref)), in data
     errors, equals minus the H2 table of the histogram probe (exact - old linear prediction at theta_A) within 0.3 data
     errors, per cell, for mean and variance.  Probability 0.7.
 T3  largest |exact - linear| over the six deltas, every cell, share / mean / variance / charge, J/psi and Z, in data
     errors: below 0.3.  Probability 0.6 for J/psi, 0.7 for Z (the variance rows may be larger for kappa).
 Reported: the largest changes of the derivatives between theta = 0 and theta_ref.
"""
import os
import sys
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "2026-12-03_jpsi_table_cut_after_kernel"))
import jtc_engine as E

C = E.C
HERE = os.path.dirname(os.path.abspath(__file__))
TREF = np.array([8.907720e-04, 1.431623e-01, -2.656586e-03, 2.719059e-04, 1.664424e-04, -1.361674e-03, 1.187071e-03, 1.482207e-01, 6.100193e-03, 4.302233e-03, 5.587114e-05, -2.701891e-03])
DELTAS = [(1, -0.011), (1, 0.011), (7, -0.010), (7, 0.010), (0, 1.5e-4), (5, 2.4e-3)]
PREV = E.PREV
FIT = C.FIT
STAGE = os.environ.get("JTC_STAGE", "main")
MODE = os.environ.get("JTC_MODE", "smoke")
CELLS8 = (2, 3, 7, 8, 12, 13, 17, 18)
ALLJ = tuple(int(c) for c in C.KP.KB.BL.ALL_J) if hasattr(C.KP.KB, "BL") else (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)
H = 0.01 * E.PRIORS


def tl(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def jdump(obj, name):
    def conv(o):
        if hasattr(o, "item"):
            return o.item()
        return str(o)
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=conv)


def file_list(n_hi, n_lo):
    hi, lo = C.files(n_hi, n_lo)
    return [(p, False) for p in hi] + [(p, True) for p in lo], hi, lo


def mult_for(hi, lo):
    return (len(lo) * C.RHO + len(hi)) / (len(lo) * C.RHO) if lo else 1.0


# ------------------------------------------------------------------------------------------------ main
def derivs(m_minus, m_plus, h, keys=("fw", "mean", "var", "charge", "n")):
    return {c: {k: (m_plus[c][k] - m_minus[c][k]) / (2.0 * h) for k in keys} for c in m_plus}


def stage_main():
    smoke = MODE == "smoke"
    seed = int(os.environ.get("JTC_SEED", 20261299 if smoke else 20261204))
    n_hi, n_lo = (3, 2) if smoke else (200, 50)
    rec5 = np.load(C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    files, hi, lo = file_list(n_hi, n_lo)
    mult = mult_for(hi, lo)
    tag = "_smoke" if smoke else ""
    th, jb = {"t0": None}, {}
    jb["t0"] = ["W1.after.all", "W1.after.ev", "W1.after.od", "W2.after.all", "W1.gen.all", "W1.none.all", "W1.after.all.wsq"]
    for k in range(12):
        for sgn, ss in ((1, "+"), (-1, "-")):
            th["p%d%s" % (k, ss)] = E.theta_vec(k, sgn * H[k]); jb["p%d%s" % (k, ss)] = ["W1.after.all", "W1.after.ev", "W1.after.od"]
            th["q%d%s" % (k, ss)] = E.theta_vec(k, sgn * 0.5 * H[k]); jb["q%d%s" % (k, ss)] = ["W1.after.all"]
            th["r%d%s" % (k, ss)] = E.theta_vec(k, sgn * 2.0 * H[k]); jb["r%d%s" % (k, ss)] = ["W1.after.all"]
    tt = 0.1 * E.PRIORS * np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1.0])
    th["test"] = tt; jb["test"] = ["W1.after.all"]
    th["KD_a0"] = E.theta_vec(0, 5e-3); jb["KD_a0"] = ["W1.after.all", "W1.gen.all"]
    th["KD_a1"] = E.theta_vec(6, 5e-3); jb["KD_a1"] = ["W1.after.all", "W1.gen.all"]
    for i, (k, dl) in enumerate(DELTAS):
        th["lin%d" % i] = E.theta_vec(k, dl); jb["lin%d" % i] = ["W1.after.all"]
    th = {kk: (TREF.copy() if v is None else TREF + v) for kk, v in th.items()}
    tl("main %s (around theta_ref): seed %d, %d hi + %d lo files, multiplier %.2f, %d thetas" % (MODE, seed, len(hi), len(lo), mult, len(th)))
    t0 = time.time()
    out = E.run(E.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, seed), th, jb,
                log=lambda b, n: tl("block %d, %d pairs, %.0f s" % (b, n, time.time() - t0)))
    M = lambda t, sp: E.moments_of(out[(t, sp)])
    base = M("t0", "W1.after.all")
    adopted = json.load(open(os.path.join(FIT, "ktheta_v5_J_jpg2full_full.json"), encoding="utf-8"))
    # the table, exactly the adopted structure
    d = {}
    for k in range(12):
        dk = derivs(M("p%d-" % k, "W1.after.all"), M("p%d+" % k, "W1.after.all"), H[k])
        d[str(k)] = {str(c): {kk: float(v) for kk, v in dk[c].items()} for c in dk}
    l3 = {}
    for k in range(12):
        dh = derivs(M("q%d-" % k, "W1.after.all"), M("q%d+" % k, "W1.after.all"), 0.5 * H[k])
        ratios = []
        for c in CELLS8:
            for key in ("mean", "var"):
                a_, b_ = d[str(k)][str(c)][key], dh[c][key]
                big = max(abs(a_), abs(b_))
                if big > 0 and (key == "mean" and big > 1e-6 or key == "var" and big > 1e-5):
                    ratios.append(b_ / a_)
        l3[str(k)] = float(np.median(ratios)) if ratios else float("nan")
    direct = M("test", "W1.after.all")
    l2 = {"mean": 0.0, "var": 0.0, "fw": 0.0, "charge": 0.0}
    for c in CELLS8:
        for key in l2:
            pred = base[c][key] + sum(d[str(k)][str(c)][key] * tt[k] for k in range(12))
            l2[key] = max(l2[key], abs(pred - direct[c][key]))
    table = {"theta_ref": TREF.tolist(), "res": "J", "step_fraction": 0.01, "stride_der": 1, "priors": E.PRIORS.tolist(),
             "theta0": {str(c): {k: float(base[c][k]) for k in ("fw", "n", "mean", "var", "charge")} for c in CELLS8},
             "theta0_source": "jtc_build.py main %s: loose pool (generator cut 7.0/12.0), %d hi + %d lo JPG2 files, W1, steps on the "
                              "corrected pT after kernel and correction, unique draws per 5M-pair block, seed %d (probe level)" % (MODE, len(hi), len(lo), seed),
             "d": d, "h": {str(k): float(H[k]) for k in range(12)}, "test_theta": tt.tolist(),
             "derivative_source": "jtc_build.py main %s: same pool, same draws at every theta, step 1 percent of the prior, "
                                  "central differences, stride 1" % MODE,
             "L2_abs_error": l2, "L3_step_ratio_median": l3}
    jdump(table, "jtc_table%s.json" % tag)
    # W2 base
    w2 = M("t0", "W2.after.all")
    jdump({"source": "W2 (T1 = 1 below the generator-level steps), theta = 0, same rows and draws as the table",
           "theta0": {str(c): {k: float(w2[c][k]) for k in ("fw", "n", "mean", "var", "charge")} for c in CELLS8}}, "jtc_w2_base%s.json" % tag)
    # extras: sampling errors, even/odd, 2 percent, KD
    ex = {"theta_ref": TREF.tolist(), "seed": seed, "n_hi": len(hi), "n_lo": len(lo), "multiplier": mult, "cells": {}}
    sums = out[("t0", "W1.after.all")]
    wsq = out[("t0", "W1.after.all.wsq")]
    for c in CELLS8:
        s, q = sums[c], wsq[c]
        n = s["n_win"]
        mean_x = s["sum_m"] / n - E.M0
        S = [q["w2"], q["w2x"], q["w2x2"], q["w2x3"], q["w2x4"]]
        cen2 = S[2] - 2 * mean_x * S[1] + mean_x ** 2 * S[0]                     # sum w^2 (x - xbar)^2
        cen4 = S[4] - 4 * mean_x * S[3] + 6 * mean_x ** 2 * S[2] - 4 * mean_x ** 3 * S[1] + mean_x ** 4 * S[0]
        var = s["sum_m2"] / n - (s["sum_m"] / n) ** 2
        qbar = s["sum_q"] / n
        cq = q["w2q2"] - 2 * qbar * q["w2q"] + qbar ** 2 * S[0]
        n_eff = n * n / S[0]
        e_mean = np.sqrt(cen2) / n
        e_var = np.sqrt(max(cen4 - 2 * var * cen2 + var ** 2 * S[0], 0.0)) / n
        e_q = np.sqrt(max(cq, 0.0)) / n
        ex["cells"][str(c)] = {"sum_w_window": n, "sum_w2_window": S[0], "n_eff": n_eff,
                               "mean_qv": qbar, "mean_qv2": s["sum_q2"] / n,
                               "err_mean_MeV": 1e3 * e_mean, "err_var": e_var, "err_var_pct": 100 * e_var / var, "err_charge": e_q,
                               "base_mean": base[c]["mean"], "base_var": base[c]["var"]}
    ex["adopted_vs_new"] = {}
    for c in CELLS8:
        a = adopted["theta0"][str(c)]
        b = base[c]
        ex["adopted_vs_new"][str(c)] = {"dmean_MeV": 1e3 * (b["mean"] - a["mean"]), "dvar_pct": 100 * (b["var"] / a["var"] - 1),
                                        "dfw_rel_pct": 100 * (b["fw"] / a["fw"] - 1), "dcharge": b["charge"] - a["charge"],
                                        "n_new": b["n"], "n_adopted": a["n"],
                                        "gen_cut_same_pool_dmean_MeV": 1e3 * (M("t0", "W1.gen.all")[c]["mean"] - a["mean"]),
                                        "gen_cut_same_pool_dvar_pct": 100 * (M("t0", "W1.gen.all")[c]["var"] / a["var"] - 1)}
    st = json.load(open(os.path.join(FIT, "kstage.json"), encoding="utf-8"))["J"]["cells"]
    lin = {}
    for i, (k, dl) in enumerate(DELTAS):
        ex_ = M("lin%d" % i, "W1.after.all")
        rows = {}
        for c in CELLS8:
            s_ = st[str(c)]
            err = {"fw": base[c]["fw"] / np.sqrt(s_["data_window"]), "mean": s_["sd_mean"], "var": s_["sd_var"], "charge": float(np.sqrt(s_["sd_charge"]))}
            rows[str(c)] = {key: {"exact_minus_linear": ex_[c][key] - (base[c][key] + d[str(k)][str(c)][key] * dl)} for key in err}
            for key in err:
                rows[str(c)][key]["in_data_errors"] = rows[str(c)][key]["exact_minus_linear"] / err[key]
        lin["%s%+g" % (["a_g0","kappa_g0","c_g0","s_g0","d_g0","eps_g0","a_g1","kappa_g1"][k], dl)] = rows
    ex["linearity"] = lin
    jdump({"theta_ref": TREF.tolist(), "res": "J", "deltas": [[k, dl] for k, dl in DELTAS], "cells": lin}, "linearity%s.json" % ("_smoke" if smoke else "_J"))
    # derivative table: largest changes
    ch = []
    names = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
    for k in range(12):
        for c in CELLS8:
            for key in ("fw", "mean", "var", "charge"):
                a_, b_ = adopted["d"][str(k)][str(c)][key], d[str(k)][str(c)][key]
                ch.append({"param": names[k], "cell": c, "row": key, "adopted": a_, "new": b_, "rel": (b_ - a_) / abs(a_) if a_ else float("nan"),
                           "abs_in_prior_units": (b_ - a_) * E.PRIORS[k]})
    ex["derivative_changes"] = ch
    # even / odd
    eo = {}
    for k in range(12):
        ev = derivs(M("p%d-" % k, "W1.after.ev"), M("p%d+" % k, "W1.after.ev"), H[k])
        od = derivs(M("p%d-" % k, "W1.after.od"), M("p%d+" % k, "W1.after.od"), H[k])
        eo[names[k]] = {key: {str(c): {"even": ev[c][key], "odd": od[c][key], "full": d[str(k)][str(c)][key]} for c in CELLS8} for key in ("mean", "var", "fw", "charge")}
    ex["even_odd"] = eo
    # 2 percent step
    st = {}
    for k in range(12):
        d2 = derivs(M("r%d-" % k, "W1.after.all"), M("r%d+" % k, "W1.after.all"), 2 * H[k])
        st[names[k]] = {key: {str(c): {"d1pct": d[str(k)][str(c)][key], "d2pct": d2[c][key]} for c in CELLS8} for key in ("mean", "var", "fw")}
    ex["step_check"] = st
    # KD
    kd = {}
    for tid in ("KD_a0", "KD_a1"):
        a_ = M(tid, "W1.after.all"); g_ = M(tid, "W1.gen.all"); b0 = M("t0", "W1.after.all"); g0 = M("t0", "W1.gen.all")
        kd[tid] = {str(c): {"n_tot_after_pct": 100 * (out[(tid, "W1.after.all")][c]["n_tot"] / out[("t0", "W1.after.all")][c]["n_tot"] - 1),
                            "n_tot_gen_pct": 100 * (out[(tid, "W1.gen.all")][c]["n_tot"] / out[("t0", "W1.gen.all")][c]["n_tot"] - 1),
                            "n_win_after_pct": 100 * (a_[c]["n"] / b0[c]["n"] - 1),
                            "dmean_MeV_after": 1e3 * (a_[c]["mean"] - b0[c]["mean"])} for c in CELLS8}
    ex["KD"] = kd
    ex["n_tot_theta0"] = {str(c): {"after": out[("t0", "W1.after.all")][c]["n_tot"], "gen": out[("t0", "W1.gen.all")][c]["n_tot"],
                                   "none": out[("t0", "W1.none.all")][c]["n_tot"]} for c in CELLS8}
    ex["wall_s"] = time.time() - t0
    jdump(ex, "jtc_extras%s.json" % tag)
    tl("wrote table and extras (%s), %.0f s" % (MODE, ex["wall_s"]))
    for c in CELLS8:
        r = ex["adopted_vs_new"][str(c)]; e = ex["cells"][str(c)]
        tl("cell %2d: new-adopted dmean %+.3f MeV dvar %+.3f %% dfw %+.3f %% | gen-cut-same-pool dmean %+.3f dvar %+.3f | err mean %.3f MeV var %.3f %% n_eff %.0f" % (
            c, r["dmean_MeV"], r["dvar_pct"], r["dfw_rel_pct"], r["gen_cut_same_pool_dmean_MeV"], r["gen_cut_same_pool_dvar_pct"],
            e["err_mean_MeV"], e["err_var_pct"], e["n_eff"]))
    for tid in ("KD_a0", "KD_a1"):
        tl("%s n_tot after-cut %% : %s ; gen-cut %% : %s" % (tid, [round(kd[tid][str(c)]["n_tot_after_pct"], 3) for c in CELLS8],
                                                              [round(kd[tid][str(c)]["n_tot_gen_pct"], 3) for c in CELLS8]))
    tl("L2 %s ; L3 %s" % ({k: "%.2e" % v for k, v in l2.items()}, {k: round(v, 3) for k, v in l3.items()}))


if __name__ == "__main__":
    stage_main()
