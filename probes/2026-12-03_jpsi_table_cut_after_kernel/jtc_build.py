# -*- coding: utf-8 -*-
"""The J/psi model table with the trigger steps cut AFTER the kernel and the correction layer, at general theta.
Probe level, sandbox seeds; numbers are not to be quoted.  Written 2026-12-03 BEFORE the runs.

What the table is.  Pool: the loose pool of ../2026-12-03_jpsi_step_after_kernel (all 250 JPG2 files, generator cut
7.0 / 12.0 GeV on the muons, fifth-version weights W1 = T1 clamped to the edge bin as the nominal; W2 = T1 = 1 below the
generator-level steps for a systematic row).  Per row the kernel gives the smeared muons; at theta the correction layer
(g3fit3_gpu.chunk_entries) gives the corrected pT p1, p2 and from them the mass; the steps (softer p >= 8, harder p >=
13) are applied to THE SAME corrected p1, p2, the window 2.95-3.25 to the corrected mass.  Per cell: fw = n_win / n_tot
with n_tot = sum of w over the pairs that pass the mass range, the cell lookup (on the corrected pair pT and |eta|) and
the steps AT THAT THETA (so the share is of the selected pairs, and the full-range yield that the fit takes from
S = n/fw is the selected yield at theta = 0); mean = sum w m / n_win; var = sum w m^2 / n_win - mean^2 (no n-1);
charge = sum w qv / n_win with qv = +-(1/p1 - 1/p2) as bg_layer defines it (corrected p); n = n_win.  Derivatives:
central differences, step h = 1 percent of the prior, the same kernel draws at every theta (the kernel smear does not
depend on theta, so one kernel evaluation per block serves all 77 thetas).  Draws: pairs of ~5M are concatenated into
a block with its own seed list [seed, block] (the per-file protocol of kpool_v5.py reuses the same draws in every
file, see Known answer KA2) and the kernel cuts them in 2M-pair chunks.

kfit.model("J") loads the table via os.path.join(HERE, os.environ["KF_J_MODEL"]); an ABSOLUTE path in KF_J_MODEL wins
over HERE, so no copy is needed (checked in kfit.py, lines 72-77).

Known answers and predictions (probabilities), written before running.
 KA1 (engine = adopted derivative code path).  The engine on the adopted pool (the dump jpg2_pool_250_half.npz, one
     block, seed list [20261129], 2M chunks, cut on GENERATOR pT) reproduces the derivatives of
     ktheta_v5_J_jpg2_d_full.json (that file is the source of the adopted table's "d"; derivative_source says so) to a
     relative 1e-6 of each (parameter, quantity) row's largest entry, and the stride-1 base of kpool_dump.json to
     1e-9 relative.  0.75.  (GPU sums are not bit-reproducible; the derivative amplifies 1e-13 sum noise by 1e4.)
 KA2 (cause of the earlier K1 miss).  The adopted table's theta0 is NOT from the pass that gave the derivatives: it is
     kpool_v5.json "jpg2_all", made one FILE at a time with the same seed list [20261129] for every file; a file is
     < 2M pairs, so every file uses the same first draws.  (i) The engine in per-file mode on kpool_v5.one_file's rows
     (cut 7.5 / 12.5, w5 > 0), seed 20261129, reproduces kpool_v5.json to 1e-9 (mean, var, fw).  0.8.
     (ii) the same loose rows, W1, gen cut, per-file mode, with four seeds (20261203, 20261301, 20261302, 20261303):
     the seed-to-seed standard deviation of each cell's window mean is >= 0.02 MeV in at least six of eight cells and
     the variance's >= 0.1 percent in at least six of eight.  0.6.  (iii) the unique-draw gen-cut base numbers of the
     main compile differ from kpool_v5.json by less than 0.1 MeV and 0.4 percent everywhere.  0.7.
 KB. Per-file mode, loose rows, W1, seed 20261203: the engine's sums for "cut after kernel at theta = 0" and "cut on
     generator pT" equal jsa_real.json's b_W1 and a sums (the earlier run, same rows, same seed) to a relative 1e-9
     in every sum of every cell.  0.85.  (The table itself uses unique draws, so its theta = 0 numbers differ from the
     earlier b_W1 by draw noise; reported.)
 KC. Smear switched off, theta = 0, 5 hi + 2 lo files: cut after = cut on generator, every sum equal to relative 1e-12.
     0.9.  (And at a theta with only a_g0 non-zero: not equal, as it should be, because the correction moves pT.)
 KD. theta = (a_g0 = +5e-3, others 0).  a is added to the relative deviation, so pT falls by about 0.5 percent for the
     muons with |eta| < 1.2.  With a local pT^-n spectrum above a threshold the pair count above falls by
     (n - 1) x 0.005; from the earlier migration shares (0.4 (n-1) sigma_r) with sigma_r = 1.5 percent, n - 1 = 4.0 for
     cell 2 and 5.6 for cell 7 and 0.4 for cells 3 and 8.  Prediction: n_tot(theta)/n_tot(0) - 1 = -2.0 percent
     (between -1.0 and -4.0) in cell 2, -2.8 percent (between -1.5 and -5.0) in cell 7, between -0.05 and -0.6 percent
     in cells 3 and 8, between 0 and -2 percent in cell 12 (the muons with |eta| < 1.2 inside it), and above -0.3 percent
     in 13, 17, 18.  With the cut on generator pT the same n_tot changes by less than 0.3 percent in every cell (only
     cell migration).  0.5 for the whole statement.  Same with a_g1 = +5e-3 on cells 12, 13, 17, 18 (cell 17 about -3
     percent), 0.4.
 Reported, not judged: derivatives from even and from odd pair indices (kappa variance, as the note of 2026-11-29);
     the derivative at 2 percent of the prior against 1 percent for every parameter (a, kappa, eps in the NOTE).
 Table predictions.  P1 the new theta = 0 window mean minus the adopted theta0 is positive in all eight cells and within
     0.15 MeV of the earlier (b_W1 - adopted) values (0.98, 0.10, 1.82, 0.20, 3.08, 0.36, 4.84, 0.59 MeV) in every cell
     (0.7); P2 the variance changes by +0.02 to +1.5 percent likewise (0.7); P3 the largest change in the derivative
     table is in d(mean)/d a or d(var)/d kappa of the |eta| > 1.2 cells and is below 10 percent (0.4); P4 the model's
     own sampling error of the window mean is below 0.05 MeV in every cell, of the variance below 0.3 percent (0.6).

usage: python -B jtc_build.py   env JTC_STAGE = ka1 | ka2kb | kc | main ; JTC_MODE = smoke | real (for main);
       JTC_SEED overrides the seed.
"""
import glob
import json
import os
import sys
import time

import numpy as np

import jtc_engine as E

C = E.C
HERE = E.HERE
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


# ------------------------------------------------------------------------------------------------ KA1
def stage_ka1():
    z = np.load(os.path.join(os.path.dirname(C.KP.KV.CACHE), "jpg2_pool_250_half.npz"))
    pool = {"n": int(z["n"][0])}
    for k in ("q", "pt", "gpt", "eta", "phi"):
        pool[k] = z[k]
    w = z["w"].astype(np.float64)
    thetas = {"t0": None}
    jobs = {"t0": ["W1.gen.all"]}
    for k in range(12):
        thetas["p%d+" % k], thetas["p%d-" % k] = E.theta_vec(k, H[k]), E.theta_vec(k, -H[k])
        jobs["p%d+" % k] = jobs["p%d-" % k] = ["W1.gen.all"]
    tl("ka1: pool %d pairs" % pool["n"])
    out = E.run([(pool, {"w1": w, "w2": w}, [20261129])], thetas, jobs, log=lambda b, n: tl("block %d (%d)" % (b, n)))
    mom = {t: E.moments_of(out[(t, "W1.gen.all")]) for t in thetas}
    ref = json.load(open(os.path.join(FIT, "ktheta_v5_J_jpg2_d_full.json"), encoding="utf-8"))
    res = {"derivative": {}, "base": {}}
    worst_all = 0.0
    for k in range(12):
        for key in ("fw", "mean", "var", "charge", "n"):
            mine = {c: (mom["p%d+" % k][c][key] - mom["p%d-" % k][c][key]) / (2 * H[k]) for c in CELLS8}
            adopted = {c: ref["d"][str(k)][str(c)][key] for c in CELLS8}
            scale = max(abs(adopted[c]) for c in CELLS8)
            rel = max(abs(mine[c] - adopted[c]) for c in CELLS8) / scale if scale > 0 else 0.0
            res["derivative"]["%d.%s" % (k, key)] = rel
            worst_all = max(worst_all, rel)
    kd = json.load(open(os.path.join(FIT, "kpool_dump.json"), encoding="utf-8"))["moments"]
    wb = 0.0
    for c in CELLS8:
        for key, rk in (("mean", "mean"), ("var", "var"), ("fw", "fw"), ("charge", "charge")):
            a, b = mom["t0"][c][key], kd[str(c)][rk]
            wb = max(wb, abs(a - b) / max(abs(b), 1e-30))
    res["worst_derivative_rel_to_row_scale"] = worst_all
    res["worst_base_rel"] = wb
    res["KA1_passed"] = bool(worst_all <= 1e-6 and wb <= 1e-9)
    tl("KA1: worst derivative %.3e (line 1e-6), worst base %.3e (line 1e-9) -> %s" % (worst_all, wb, res["KA1_passed"]))
    jdump(res, "ka1.json")


# ------------------------------------------------------------------------------------------------ KA2 and KB
def stage_ka2kb():
    rec5 = np.load(C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    files, hi, lo = file_list(200, 50)
    mult = mult_for(hi, lo)
    # (i) adopted rows, per-file, seed 20261129, gen cut -> kpool_v5.json
    tot = {}
    blocks = E.blocks_from_files(files, rec5, (7.5, 12.5), 0, mult, 20261129, unique=False, adopted=True)
    tl("ka2(i): adopted rows, per-file")
    part = E.run(blocks, {"t0": None}, {"t0": ["W1.gen.all"]}, log=lambda b, n: (tl("file %d" % b) if b % 50 == 0 else None))
    mom = E.moments_of(part[("t0", "W1.gen.all")])
    ref = json.load(open(os.path.join(FIT, "kpool_v5.json"), encoding="utf-8"))["cells"]
    r1 = {}
    for c in CELLS8:
        a, b = mom[c], ref[str(c)]["jpg2_all"]
        r1[str(c)] = {"dmean_MeV": 1e3 * (a["mean"] - b["mean"]), "dvar_rel": a["var"] / b["var"] - 1, "dfw_rel": a["fw"] / b["fw"] - 1}
    res = {"ka2_i": r1, "ka2_i_passed": bool(all(abs(v["dmean_MeV"]) < 1e-6 and abs(v["dvar_rel"]) < 1e-9 and abs(v["dfw_rel"]) < 1e-9 for v in r1.values()))}
    tl("KA2(i): max |dmean| %.2e MeV, |dvar| %.2e, |dfw| %.2e -> %s" % (
        max(abs(v["dmean_MeV"]) for v in r1.values()), max(abs(v["dvar_rel"]) for v in r1.values()),
        max(abs(v["dfw_rel"]) for v in r1.values()), res["ka2_i_passed"]))
    # (ii) and KB: loose rows, per file; four seeds
    seeds = [20261203, 20261301, 20261302, 20261303]
    tot = {s: {} for s in seeds}
    for i, (path, is_lo) in enumerate(files):
        r = C.load_loose(path, rec5, (7.0, 12.0))
        if r is None:
            continue
        pool, w1, w2, pto = r
        if is_lo:
            m = pto < 20.0
            w1 = np.where(m, w1 * mult, w1)
            w2 = np.where(m, w2 * mult, w2)
        for s in seeds:
            o = E.run([(pool, {"w1": w1, "w2": w2}, [s])], {"t0": None}, {"t0": ["W1.gen.all", "W1.after.all", "W2.after.all"]})
            C.add_into(tot[s], {k[1]: v for k, v in o.items()})
        if (i + 1) % 25 == 0:
            tl("loose per-file %d/%d" % (i + 1, len(files)))
    # KB against jsa_real.json
    jr = json.load(open(os.path.join(PREV, "jsa_real.json"), encoding="utf-8"))["sums"]
    kb = {}
    worst = 0.0
    for mine, theirs in (("W1.gen.all", "a"), ("W1.after.all", "b_W1"), ("W2.after.all", "b_W2")):
        for c in CELLS8:
            for j in C.SUMS:
                x, y = tot[20261203][mine][c][j], jr[theirs][str(c)][j]
                worst = max(worst, abs(x - y) / max(abs(y), 1e-30))
    res["KB_worst_relative"] = worst
    res["KB_passed"] = bool(worst <= 1e-9)
    tl("KB: worst relative difference over all sums %.3e (line 1e-9) -> %s" % (worst, res["KB_passed"]))
    # KA2 (ii): seed scatter of 'a' (gen cut) per cell
    mm = {s: E.moments_of(tot[s]["W1.gen.all"]) for s in seeds}
    sc = {}
    for c in CELLS8:
        m = np.array([mm[s][c]["mean"] for s in seeds]) * 1e3
        v = np.array([mm[s][c]["var"] for s in seeds])
        sc[str(c)] = {"mean_MeV_by_seed": m.tolist(), "sd_mean_MeV": float(m.std(ddof=1)),
                      "var_pct_sd": float(100 * v.std(ddof=1) / v.mean()),
                      "kpool_v5_mean_minus_seedmean_MeV": float(1e3 * ref[str(c)]["jpg2_all"]["mean"] - m.mean()),
                      "kpool_v5_var_minus_seedmean_pct": float(100 * (ref[str(c)]["jpg2_all"]["var"] / v.mean() - 1))}
    res["seed_scatter"] = sc
    res["ka2_ii_passed"] = bool(sum(s["sd_mean_MeV"] >= 0.02 for s in sc.values()) >= 6 and sum(s["var_pct_sd"] >= 0.1 for s in sc.values()) >= 6)
    tl("KA2(ii): sd of window mean over seeds (MeV) %s ; variance sd %% %s -> %s" % (
        [round(sc[str(c)]["sd_mean_MeV"], 3) for c in CELLS8], [round(sc[str(c)]["var_pct_sd"], 3) for c in CELLS8], res["ka2_ii_passed"]))
    jdump(res, "ka2kb.json")


# ------------------------------------------------------------------------------------------------ KC
def stage_kc():
    rec5 = np.load(C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    files, hi, lo = file_list(5, 2)
    mult = mult_for(hi, lo)
    th = {"t0": None, "a0": E.theta_vec(0, 5e-3)}
    jb = {"t0": ["W1.gen.all", "W1.after.all"], "a0": ["W1.gen.all", "W1.after.all"]}
    out = E.run(E.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, 20261204), th, jb, smear=False)
    worst = 0.0
    for c in CELLS8:
        for j in C.SUMS:
            x, y = out[("t0", "W1.gen.all")][c][j], out[("t0", "W1.after.all")][c][j]
            worst = max(worst, abs(x - y) / max(abs(y), 1e-30))
    diff_a = max(abs(out[("a0", "W1.after.all")][c]["n_tot"] / out[("a0", "W1.gen.all")][c]["n_tot"] - 1) for c in CELLS8)
    res = {"KC_worst_relative": worst, "KC_passed": bool(worst <= 1e-12), "a0_after_vs_gen_n_tot_max_rel_diff": diff_a}
    tl("KC: worst relative %.3e (line 1e-12) -> %s ; at a_g0 = 5e-3 the two differ by up to %.3e (should be > 0)" % (worst, res["KC_passed"], diff_a))
    jdump(res, "kc.json")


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
    tl("main %s: seed %d, %d hi + %d lo files, multiplier %.2f, %d thetas" % (MODE, seed, len(hi), len(lo), mult, len(th)))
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
    table = {"res": "J", "step_fraction": 0.01, "stride_der": 1, "priors": E.PRIORS.tolist(),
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
    ex = {"seed": seed, "n_hi": len(hi), "n_lo": len(lo), "multiplier": mult, "cells": {}}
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
    {"ka1": stage_ka1, "ka2kb": stage_ka2kb, "kc": stage_kc, "main": stage_main}[STAGE]()
