# -*- coding: utf-8 -*-
"""The Z model table with the data-stage weight A x T x U on the pool.  Probe level, sandbox seeds; numbers are not to
be quoted.  Written 2026-12-03 BEFORE the runs.

What I read (file -> function -> line; all opened):
 Which Z table the fit loads now.  kfit.py:model("Z") (lines 72-87) reads theta = 0 from HERE/kbackend_theta0.json
 ["cells"]["Z"]["moments"] and the derivatives from HERE/ktheta_full.json ["res"]["Z"]["d"].  The alternative file
 (KF_J_MODEL) is only read for res == "J" (line 73), so for Z my files have to be copied over, or kfit patched.
 How they were compiled:  theta = 0: kbackend.py main(), stride 1 (all 12,046,333 pairs of ZTG1-r part_*.bin[:24],
 pool from bg_layer.pools(), line 160), ONE make_model of the whole pool (6 chunks of 2M), seed list [20261129],
 unit weights (kbackend.py line 49: weights = None for Z).  Derivatives: ktheta.py with KT_STRIDE = 2 (the stored
 "stride" is 2, 6,023,167 pairs, idx = arange(0, n, 2)), same seed list [20261129], central differences at 1 percent of
 the prior (the stored "step_fraction"), unit weights.
 What T and U were fitted on.  z_weights_v2.py:Tables.__init__ lines 103-108: gx = log1p(gen["pt"]), gy from
 gen["absy"], gu = ubin(gen["lo"], gen["hi"]) with gen = gen_of(a) (lines 159-161: columns 1, 2, 3, 7 of the
 generator-level pair, the muons after radiation); rows() (line 123-124) = w x t_rows() x u[gu], i.e. T and U are
 FUNCTIONS OF THE GENERATOR-LEVEL pair pT, |y|, and the two muon pT.  fit() (lines 126-144) adjusts the tables so that the
 weighted histogram of the SAME rows binned in the POST-KERNEL variables (kp["pt"], kp["absy"], kp["lo"], kp["hi"] from
 kernel_pairs, lines 61-81) equals the data's.  So the tables are fitted THROUGH the kernel but are functions of the
 generator-level variables; the parity note (2026-12-03_selection_parity) is right about the fit and about zuw.py, but
 evaluating on generator-level variables is what the fit defines (Tables3 in z_weights_v3.py repeats this with T
 interpolated in |y| and U free below p_free = 30).  A: zuw.py lines 107-121 (and zang.py), on the generator-level decay
 angles and the pair pT and |y|; the ATLAS table over PYTHIA's own from full_*.bin.
 Therefore the NOMINAL weight is A x T x U evaluated on generator-level quantities = variant (ii) = what zuw.py
 evaluated.  I also compute, as a DIAGNOSTIC (variant v, "PK"), T and U evaluated on the post-kernel, post-correction
 pair pT, |y| and muon pT (A stays generator-level), which is what the parity note's wording would suggest; it is not the
 function that was fitted.  Variant (iv), U boundary at 25 GeV: z_weights_v3.py:data() fitted the 25 GeV tables but
 np.savez was called only for the 30 GeV ones (line 142-146), so the recipe for 25 does not exist as a file; refitting
 needs the data pass and a changed save path; not done here.

Variants at theta = 0: (i) unit weight (the adopted model), (ii) ATU on generator quantities (what zuw.py did),
(iii) the nominal = (ii) by the reading above (written to its own file; identical numbers), (iv) absent, (v) PK diagnostic,
and "lo8": (ii) with the corrected softer muon >= 8 GeV imposed (does the region near 8 GeV matter).

Known answers (lines written before running):
 ZA  Variant (i) in the adopted protocols reproduces the adopted Z table.  Base: stride 1, one block, seed list
     [20261129], unit weight, versus kbackend_theta0.json: relative difference <= 1e-9 in fw, mean, var, charge, n.
     Derivatives: idx = arange(0, n, 2), same seed, h = 1 percent: versus ktheta_full.json, per (parameter, quantity)
     the largest difference over the six cells relative to that row's largest entry: <= 1e-5 for fw, mean, charge, n and
     <= 1e-4 for var (the J/psi case: 1.4e-5 on the variance rows of c, s, d at GPU noise).  Probability 0.75.
 ZB  Variant (ii) minus (i) in the same stride-2 protocol (the one zuw.py used: KB.model_cell_sums stride 2, w_override)
     reproduces zuw.json["shift"]["ATU"]: fw relative shift <= 1e-8, dmean <= 1e-8 GeV (1e-5 MeV), dvar <= 1e-8 relative,
     dcharge <= 1e-10 per cell.  Probability 0.8.
 ZC  Kernel smearing off (relative deviation zero; the angles also set to the generator's so that the post-kernel pair
     pT and |y| are the generator ones): variant PK equals variant (ii) to <= 1e-5 MeV in the mean, 1e-8 relative in the
     variance, 1e-8 in fw.  Probability 0.6 (the generator's pair pT is a float32 column; the sum of the two muons in
     float64 differs from it by ~1e-7).
 ZD  The torch implementation of T and U on generator quantities ("GT") equals the numpy one ("ATU") in the window sums
     to 1e-9 relative.  Probability 0.9.
 Reported, not judged: even/odd halves of the derivatives; 1 percent against 2 percent steps for a, kappa.

Predictions (probabilities):
 Z1  (iii) = (ii) exactly (the same code, same draws).  0.95.
 Z2  (ii) minus (i), window mean: all six cells within 0.5 to 8 MeV in absolute value, the largest in cell 19, 4 to 8
     MeV there (zuw.json says 6.61; this is a different stride so the number moves by draw noise).  0.7.
 Z3  (v) minus (ii), window mean: |difference| < 3 MeV in every cell and >= 0.3 MeV in at least two.  0.5.
 Z4  Imposing the corrected softer muon >= 8 GeV on (ii) removes less than 0.5 percent of the window weight and moves the
     window mean by less than 1 MeV in every cell (the weight U is 0.24 to 0.007 for softer muons in 6-8 GeV and zero below).
     0.6.
 Z5  The model's sampling error of the window mean (weighted, from sum w^2) is between 1 and 4 MeV in every cell and
     is more than half of the data's statistical error (3.2-4.5 MeV) in at least four cells.  0.6.
 Z6  Weighted against unit-weight derivatives (same draws): the change of (derivative x prior) is below one data
     statistical error in every row of a, kappa, eps.  0.5.

usage: python -B zt_build.py     env ZT_MODE = smoke | real
"""
import glob
import json
import os
import sys
import time

import numpy as np

import zt_engine as E

C = E.C
HERE = E.HERE
ROOT = E.ROOT
FIT = C.FIT
sys.path.insert(0, FIT)
import zuw as ZW  # noqa: E402

Z = ZW.Z
MODE = os.environ.get("ZT_MODE", "smoke")
SMOKE = MODE == "smoke"
SEED = [20261299] if SMOKE else [20261129]
CELLS = (4, 8, 9, 13, 14, 19)
H = 0.01 * E.PRIORS
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
TAG = "_smoke" if SMOKE else ""


def tl(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def jdump(obj, name):
    def conv(o):
        return o.item() if hasattr(o, "item") else str(o)
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=conv)


def build_pool(scrambled=False):
    npart = 2 if SMOKE else 24
    nown = 2 if SMOKE else 8
    rec = np.load(ZW.RECIPE)
    with open(Z.TAB, encoding="utf-8") as fh:
        tab = json.load(fh)
    fr = sorted(glob.glob(os.path.join(Z.DATADIR, "full_*.bin")))
    fs = sorted(glob.glob(os.path.join(Z.DATADIR, "part_*.bin")))[:npart]
    own = {"ATLAS": Z.accum(fr[:nown], tab["ATLAS_regularised"])}
    tgt = Z.target_tables(tab, own)
    use = tgt["ATLAS"]["use"]
    ny, npt = own["ATLAS"]["n"].shape
    W = {"A": [], "ATU": [], "gpair_pt": [], "gabsy": []}
    parts = {k: [] for k in ("q", "pt", "gpt", "eta", "phi")}
    for p in fs:
        a, col = Z.read(p)
        c, phi, _ = Z.cs_angles(col(16), col(17), col(18), col(19), col(20), col(21))
        ptb, absyb = col(14), np.abs(col(15))
        ip, iy, _, _ = Z.binning(tab["ATLAS_regularised"], ptb, absyb)
        ci, cj = np.clip(iy, 0, ny - 1), ip
        base, Hh = 1.0 + c * c, Z.harmonics(c, phi)
        f_t, f_o = base.copy(), base.copy()
        for i in use:
            f_t = f_t + tgt["ATLAS"]["A"][ci, cj, i] * Hh[i]
            f_o = f_o + own["ATLAS"]["A"][ci, cj, i] * Hh[i]
        wA = np.clip(f_t / np.clip(f_o, 1e-3, None), 0.2, 5.0)
        wA[iy < 0] = 1.0
        pt1, pt2 = col(3), col(7)
        t = ZW.t_of(rec, col(1), np.abs(col(2)))
        u = ZW.u_of(rec, np.minimum(pt1, pt2), np.maximum(pt1, pt2))
        W["A"].append(wA)
        W["ATU"].append(wA * t * u)
        W["gpair_pt"].append(col(1))
        W["gabsy"].append(np.abs(col(2)))
        cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
        parts["q"].append(cat(6, 10).astype(np.int8))
        parts["pt"].append(cat(3, 7).astype(np.float32))
        parts["gpt"].append(cat(3, 7).astype(np.float64))
        parts["eta"].append(cat(4, 8).astype(np.float32))
        parts["phi"].append(cat(5, 9).astype(np.float32))
        del a
    W = {k: np.concatenate(v) for k, v in W.items()}
    # the adopted pool layout (bg_layer.pools): all first muons of every file, then all second muons, per FILE in the
    # original; the zuw/bg_layer pool concatenates the files' [first | second] blocks.  Keep exactly that: each file's
    # array is [pt1 ; pt2] of that file, and the pool is the concatenation of the files' arrays - NOT first-muons-then-
    # second-muons over the whole pool.  The kernel layout needs the latter, so reorder.
    sizes = [int(v.size // 2) for v in parts["gpt"]]
    pool = {"n": int(sum(sizes))}
    for k, v in parts.items():
        if scrambled:      # zuw.py's layout: the files' [first | second] blocks concatenated (muon 2 of a pair is then from another event)
            pool[k] = np.concatenate(v)
        else:
            pool[k] = np.concatenate([x[:s] for x, s in zip(v, sizes)] + [x[s:] for x, s in zip(v, sizes)])
    return pool, W, len(fs)


def deriv(mm, mp, h, keys=("fw", "mean", "var", "charge", "n")):
    return {c: {k: (mp[c][k] - mm[c][k]) / (2.0 * h) for k in keys} for c in mp}


def main():
    t0 = time.time()
    pool, W, nf = build_pool()
    tl("mode %s: %d files, %d pairs; weights: mean ATU %.4f, A %.4f; %.0f s" % (MODE, nf, pool["n"], W["ATU"].mean(), W["A"].mean(), time.time() - t0))
    n = pool["n"]
    res = {}
    kt = json.load(open(os.path.join(FIT, "ktheta_full.json"), encoding="utf-8"))["res"]["Z"]
    t0json = json.load(open(os.path.join(FIT, "kbackend_theta0.json"), encoding="utf-8"))["cells"]["Z"]["moments"]
    zuw = json.load(open(os.path.join(FIT, "zuw.json"), encoding="utf-8"))
    kst = json.load(open(os.path.join(FIT, "kstage.json"), encoding="utf-8"))["Z"]["cells"]

    # ---- ZA / ZB / ZD ------------------------------------------------------------------------------------------
    idx2 = np.arange(0, n, 2)
    th = {"t0": None}
    jb = {"t0": ["none.none.all", "ATU.none.all", "GT.none.all"]}
    for k in range(12):
        th["p%d+" % k], th["p%d-" % k] = E.theta_vec(k, H[k]), E.theta_vec(k, -H[k])
        jb["p%d+" % k] = jb["p%d-" % k] = ["none.none.all"]
    out2 = E.run([(pool, W, SEED, idx2)], th, jb, log=lambda b, m: tl("stride-2 protocol done"))
    mm = {k: E.moments_of(v) for k, v in out2.items()}
    ka = {"deriv": {}}
    worst = {}
    for k in range(12):
        dd = deriv(mm[("p%d-" % k, "none.none.all")], mm[("p%d+" % k, "none.none.all")], H[k])
        for key in ("fw", "mean", "var", "charge", "n"):
            mine = {c: dd[c][key] for c in CELLS}
            ad = {c: kt["d"][str(k)][str(c)][key] for c in CELLS}
            sc = max(abs(v) for v in ad.values())
            rel = max(abs(mine[c] - ad[c]) for c in CELLS) / sc if sc > 0 else 0.0
            ka["deriv"]["%d.%s" % (k, key)] = rel
            worst[key] = max(worst.get(key, 0.0), rel)
    ka["worst_by_quantity"] = worst
    ka["ZA_derivative_passed"] = bool(all(worst[k] <= 1e-5 for k in ("fw", "mean", "charge", "n")) and worst["var"] <= 1e-4)
    tl("ZA derivatives: worst by quantity %s -> %s" % ({k: "%.2e" % v for k, v in worst.items()}, ka["ZA_derivative_passed"]))
    # ZB: stride-2 shifts of ATU against zuw.json
    zb = {}
    wz = {"fw": 0.0, "dmean": 0.0, "dvar": 0.0, "dcharge": 0.0}
    for c in CELLS:
        a_, b_ = mm[("t0", "ATU.none.all")][c], mm[("t0", "none.none.all")][c]
        mine = {"fw": a_["fw"] / b_["fw"] - 1.0, "dmean": a_["mean"] - b_["mean"], "dvar": a_["var"] / b_["var"] - 1.0, "dcharge": a_["charge"] - b_["charge"]}
        ref = zuw["shift"]["ATU"][str(c)]
        zb[str(c)] = {"mine": mine, "zuw_json": {k: ref[k] for k in mine}}
        for k in wz:
            wz[k] = max(wz[k], abs(mine[k] - ref[k]))
    ka["ZB"] = zb
    ka["ZB_worst_abs_difference"] = wz
    ka["ZB_passed"] = bool(wz["fw"] <= 1e-8 and wz["dmean"] <= 1e-8 and wz["dvar"] <= 1e-8 and wz["dcharge"] <= 1e-10)
    tl("ZB: worst |mine - zuw.json| %s -> %s" % ({k: "%.2e" % v for k, v in wz.items()}, ka["ZB_passed"]))
    # ZD: torch against numpy weights (same pass)
    zd = max(abs(out2[("t0", "GT.none.all")][c][s] / out2[("t0", "ATU.none.all")][c][s] - 1.0) for c in CELLS for s in C.SUMS if out2[("t0", "ATU.none.all")][c][s] != 0)
    ka["ZD_max_relative"] = zd
    ka["ZD_passed"] = bool(zd <= 1e-9)
    tl("ZD: torch against numpy weights, worst relative difference of any sum %.2e -> %s" % (zd, ka["ZD_passed"]))
    # base at stride 1, one block, unit weight, against kbackend_theta0.json
    out1 = E.run([(pool, W, SEED, None)], {"t0": None}, {"t0": ["none.none.all"]})
    m1 = E.moments_of(out1[("t0", "none.none.all")])
    wb = 0.0
    for c in CELLS:
        for key in ("fw", "mean", "var", "charge", "n"):
            a, b = m1[c][key], t0json[str(c)][key]
            wb = max(wb, abs(a - b) / max(abs(b), 1e-30))
    ka["ZA_base_worst_relative"] = wb
    ka["ZA_base_passed"] = bool(wb <= 1e-9)
    tl("ZA base (stride 1, adopted protocol): worst relative difference %.2e -> %s" % (wb, ka["ZA_base_passed"]))
    # ZC: smear off
    outc = E.run([(pool, W, SEED, None)], {"t0": None}, {"t0": ["ATU.none.all", "PK.none.all"]}, smear=False, align_angles=True)
    mc = {s: E.moments_of(outc[("t0", s)]) for s in ("ATU.none.all", "PK.none.all")}
    zc = {"dmean_MeV": max(1e3 * abs(mc["PK.none.all"][c]["mean"] - mc["ATU.none.all"][c]["mean"]) for c in CELLS),
          "dvar_rel": max(abs(mc["PK.none.all"][c]["var"] / mc["ATU.none.all"][c]["var"] - 1.0) for c in CELLS),
          "dfw_rel": max(abs(mc["PK.none.all"][c]["fw"] / mc["ATU.none.all"][c]["fw"] - 1.0) for c in CELLS)}
    ka["ZC"] = zc
    ka["ZC_passed"] = bool(zc["dmean_MeV"] <= 1e-5 and zc["dvar_rel"] <= 1e-8 and zc["dfw_rel"] <= 1e-8)
    tl("ZC (smear off, PK against ATU): %s -> %s" % ({k: "%.2e" % v for k, v in zc.items()}, ka["ZC_passed"]))
    jdump(ka, "zt_known%s.json" % TAG)

    # ---- the main compile ----------------------------------------------------------------------------------------
    th, jb = {"t0": None}, {}
    jb["t0"] = ["none.none.all", "ATU.none.all", "ATU.none.ev", "ATU.none.od", "PK.none.all", "ATU.lo8.all", "A.none.all", "ATU.none.all.wsq"]
    for k in range(12):
        for sgn, ss in ((1, "+"), (-1, "-")):
            th["p%d%s" % (k, ss)] = E.theta_vec(k, sgn * H[k]); jb["p%d%s" % (k, ss)] = ["ATU.none.all", "ATU.none.ev", "ATU.none.od", "none.none.all"]
            th["q%d%s" % (k, ss)] = E.theta_vec(k, sgn * 0.5 * H[k]); jb["q%d%s" % (k, ss)] = ["ATU.none.all"]
            th["r%d%s" % (k, ss)] = E.theta_vec(k, sgn * 2.0 * H[k]); jb["r%d%s" % (k, ss)] = ["ATU.none.all"]
    tt = 0.1 * E.PRIORS * np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1.0])
    th["test"] = tt; jb["test"] = ["ATU.none.all"]
    tl("main: %d thetas" % len(th))
    out = E.run([(pool, W, SEED, None)], th, jb, log=lambda b, m: tl("main pass done"))
    M = lambda t, s: E.moments_of(out[(t, s)])
    base = M("t0", "ATU.none.all")
    d = {}
    for k in range(12):
        dk = deriv(M("p%d-" % k, "ATU.none.all"), M("p%d+" % k, "ATU.none.all"), H[k])
        d[str(k)] = {str(c): {kk: float(v) for kk, v in dk[c].items()} for c in dk}
    d_unw = {}
    for k in range(12):
        dk = deriv(M("p%d-" % k, "none.none.all"), M("p%d+" % k, "none.none.all"), H[k])
        d_unw[str(k)] = {str(c): {kk: float(v) for kk, v in dk[c].items()} for c in dk}
    d_half = {}
    l3 = {}
    for k in range(12):
        dh = deriv(M("q%d-" % k, "ATU.none.all"), M("q%d+" % k, "ATU.none.all"), 0.5 * H[k])
        d_half[str(k)] = {str(c): {kk: float(v) for kk, v in dh[c].items()} for c in dh}
        ratios = []
        for c in CELLS:
            for key in ("mean", "var"):
                a_, b_ = d[str(k)][str(c)][key], dh[c][key]
                big = max(abs(a_), abs(b_))
                if big > 0 and (key == "mean" and big > 1e-6 or key == "var" and big > 1e-5):
                    ratios.append(b_ / a_)
        l3[str(k)] = float(np.median(ratios)) if ratios else float("nan")
    direct = M("test", "ATU.none.all")
    l2 = {"mean": 0.0, "var": 0.0, "fw": 0.0, "charge": 0.0}
    for c in CELLS:
        for key in l2:
            pred = base[c][key] + sum(d[str(k)][str(c)][key] * tt[k] for k in range(12))
            l2[key] = max(l2[key], abs(pred - direct[c][key]))
    cj = lambda m: {str(c): {k: float(m[c][k]) for k in ("fw", "n", "mean", "var", "charge", "q2")} for c in CELLS}
    meta = {"cells": list(CELLS), "n_pairs_used": int(n), "n_rep": 1}
    src = "zt_build.py %s: ZTG1-r part files [:%d], %d pairs, one block, seed list %s, weight A x T x U on generator quantities (z_weight_recipe_v3.npz, p_free 30), stride 1, unique h = 1 percent of the prior (probe level)" % (MODE, nf, n, SEED)
    # kbackend_theta0.json-like and ktheta_full.json-like files (what kfit.model("Z") reads)
    jdump({"stride": 1, "n_rep": 1, "cells": {"Z": {"moments": cj(base), "meta": meta}}, "source": src}, "zt_theta0%s.json" % TAG)
    jdump({"stride": 1, "step_fraction": 0.01, "priors": E.PRIORS.tolist(),
           "res": {"Z": {"base": {str(c): {k: float(base[c][k]) for k in ("fw", "mean", "var", "charge", "n")} for c in CELLS}, "d": d,
                         "h": {str(k): float(H[k]) for k in range(12)}, "test_theta": tt.tolist(),
                         "L2_direct": {str(c): {k: float(direct[c][k]) for k in ("fw", "mean", "var", "charge", "n")} for c in CELLS},
                         "L2_abs_error": l2, "L3_step_ratio_median": l3, "d_half": d_half, "meta": meta}},
           "source": src}, "zt_ktheta%s.json" % TAG)
    jdump({"res": "Z", "theta0": cj(base), "d": d, "h": {str(k): float(H[k]) for k in range(12)}, "priors": E.PRIORS.tolist(),
           "theta0_source": src, "L2_abs_error": l2, "L3_step_ratio_median": l3}, "zt_table%s.json" % TAG)
    # variants
    var_files = {"zt_var_i_unweighted%s.json" % TAG: ("none.none.all", "unit weight, the adopted model (same draws, stride 1)"),
                 "zt_var_ii_generator_ATU%s.json" % TAG: ("ATU.none.all", "A x T x U on generator-level quantities (what zuw.py did)"),
                 "zt_var_iii_nominal%s.json" % TAG: ("ATU.none.all", "nominal: the tables were fitted as functions of generator-level quantities, so (iii) = (ii) exactly"),
                 "zt_var_v_postkernel%s.json" % TAG: ("PK.none.all", "diagnostic: T and U evaluated on the post-kernel pair pT, |y| and muon pT"),
                 "zt_var_lo8%s.json" % TAG: ("ATU.lo8.all", "diagnostic: nominal with the corrected softer muon >= 8 GeV imposed")}
    for fn, (spec, desc) in var_files.items():
        mv = M("t0", spec)
        jdump({"description": desc, "theta0": cj(mv), "variant_iv": "absent: no recipe file for the 25 GeV boundary"}, fn)
    # extras
    ex = {"cells": {}, "known_ref": "zt_known.json"}
    sums, wsq = out[("t0", "ATU.none.all")], out[("t0", "ATU.none.all.wsq")]
    for c in CELLS:
        s_, q = sums[c], wsq[c]
        nn = s_["n_win"]
        mx = s_["sum_m"] / nn - E.M0
        S = [q["w2"], q["w2x"], q["w2x2"], q["w2x3"], q["w2x4"]]
        cen2 = S[2] - 2 * mx * S[1] + mx ** 2 * S[0]
        cen4 = S[4] - 4 * mx * S[3] + 6 * mx ** 2 * S[2] - 4 * mx ** 3 * S[1] + mx ** 4 * S[0]
        var = s_["sum_m2"] / nn - (s_["sum_m"] / nn) ** 2
        qb = s_["sum_q"] / nn
        cq = q["w2q2"] - 2 * qb * q["w2q"] + qb ** 2 * S[0]
        e_mean, e_var, e_q = np.sqrt(cen2) / nn, np.sqrt(max(cen4 - 2 * var * cen2 + var ** 2 * S[0], 0.0)) / nn, np.sqrt(max(cq, 0.0)) / nn
        sd = kst.get(str(c)) or {"sd_mean": float("nan"), "sd_var": float("nan"), "var": 1.0, "data_window": float("nan"), "sd_charge": float("nan")}
        ex["cells"][str(c)] = {"sum_w_window": nn, "sum_w2_window": S[0], "n_eff": nn * nn / S[0], "mean_qv": qb, "mean_qv2": s_["sum_q2"] / nn,
                               "err_mean_MeV": 1e3 * e_mean, "err_var": e_var, "err_var_pct": 100 * e_var / var, "err_charge": e_q,
                               "data_err_mean_MeV": 1e3 * sd["sd_mean"], "data_err_var_pct": 100 * sd["sd_var"] / sd["var"],
                               "data_err_count_pct": 100 / np.sqrt(sd["data_window"]), "data_err_charge": float(np.sqrt(sd["sd_charge"])) }
    ex["comparison"] = {}
    for c in CELLS:
        mi, m2, mv, ml = M("t0", "none.none.all")[c], M("t0", "ATU.none.all")[c], M("t0", "PK.none.all")[c], M("t0", "ATU.lo8.all")[c]
        f = lambda a, b: {"dmean_MeV": 1e3 * (a["mean"] - b["mean"]), "dvar_pct": 100 * (a["var"] / b["var"] - 1.0), "dfw_pct": 100 * (a["fw"] / b["fw"] - 1.0), "dcharge": a["charge"] - b["charge"]}
        ex["comparison"][str(c)] = {"iii_minus_i": f(m2, mi), "iii_minus_ii": f(m2, m2), "v_minus_ii": f(mv, m2), "lo8_minus_ii": f(ml, m2), "A_only_minus_i": f(M("t0", "A.none.all")[c], mi),
                                    "lo8_removed_share_pct": 100 * (1 - ml["n"] / m2["n"]),
                                    "adopted_theta0_vs_unweighted_here": f(mi, {k: t0json[str(c)][k] for k in ("fw", "mean", "var", "charge")})}
    ch = []
    for k in range(12):
        for c in CELLS:
            for key in ("fw", "mean", "var", "charge"):
                a_, b_ = d_unw[str(k)][str(c)][key], d[str(k)][str(c)][key]
                kc_ = kst.get(str(c)) or {"sd_mean": float("nan"), "sd_var": float("nan"), "sd_charge": float("nan"), "data_window": float("nan")}
                err = {"mean": kc_["sd_mean"], "var": kc_["sd_var"], "charge": float(np.sqrt(kc_["sd_charge"])), "fw": float(1 / np.sqrt(kc_["data_window"]) * 0.95)}[key]
                ch.append({"param": NAMES[k], "cell": c, "row": key, "unweighted_same_draws": a_, "weighted": b_,
                           "change_in_data_errors": abs(b_ - a_) * E.PRIORS[k] / err, "rel": (b_ - a_) / abs(a_) if a_ else float("nan")})
    ex["derivative_changes"] = ch
    eo = {}
    for k in range(12):
        ev = deriv(M("p%d-" % k, "ATU.none.ev"), M("p%d+" % k, "ATU.none.ev"), H[k])
        od = deriv(M("p%d-" % k, "ATU.none.od"), M("p%d+" % k, "ATU.none.od"), H[k])
        eo[NAMES[k]] = {key: {str(c): {"even": ev[c][key], "odd": od[c][key], "full": d[str(k)][str(c)][key]} for c in CELLS} for key in ("mean", "var", "fw", "charge")}
    ex["even_odd"] = eo
    st = {}
    for k in range(12):
        d2 = deriv(M("r%d-" % k, "ATU.none.all"), M("r%d+" % k, "ATU.none.all"), 2 * H[k])
        st[NAMES[k]] = {key: {str(c): {"d1pct": d[str(k)][str(c)][key], "d2pct": d2[c][key]} for c in CELLS} for key in ("mean", "var", "fw")}
    ex["step_check"] = st
    ex["weights"] = {"mean_ATU": float(W["ATU"].mean()), "mean_A": float(W["A"].mean()), "min_ATU": float(W["ATU"].min()), "max_ATU": float(W["ATU"].max()),
                     "share_zero": float((W["ATU"] == 0).mean())}
    ex["wall_s"] = time.time() - t0
    jdump(ex, "zt_extras%s.json" % TAG)
    for c in CELLS:
        e, cp = ex["cells"][str(c)], ex["comparison"][str(c)]
        tl("cell %2d: (iii)-(i) mean %+.2f MeV var %+.2f %% fw %+.3f %% q %+.1e | (v)-(ii) %+.2f MeV %+.2f %% | lo8-(ii) %+.2f MeV removed %.3f %% | err mean %.2f MeV (data %.2f) var %.2f %% n_eff %.2e" % (
            c, cp["iii_minus_i"]["dmean_MeV"], cp["iii_minus_i"]["dvar_pct"], cp["iii_minus_i"]["dfw_pct"], cp["iii_minus_i"]["dcharge"],
            cp["v_minus_ii"]["dmean_MeV"], cp["v_minus_ii"]["dvar_pct"], cp["lo8_minus_ii"]["dmean_MeV"], cp["lo8_removed_share_pct"],
            e["err_mean_MeV"], e["data_err_mean_MeV"], e["err_var_pct"], e["n_eff"]))
    tl("L2 %s ; L3 %s ; %.0f s" % ({k: "%.2e" % v for k, v in l2.items()}, {k: round(v, 3) for k, v in l3.items()}, time.time() - t0))


if __name__ == "__main__":
    main()
