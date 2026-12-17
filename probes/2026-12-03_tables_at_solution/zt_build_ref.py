# -*- coding: utf-8 -*-
"""Both model tables expanded at the fitted point theta_ref instead of at theta = 0 (probe level, sandbox seeds;
numbers not to be quoted).  Written 2026-12-03 BEFORE the runs.  This script is the Z script zt_build.py of the earlier directory with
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "2026-12-03_z_table_weighted"))
import zt_engine as E

C = E.C
HERE = os.path.dirname(os.path.abspath(__file__))
TREF = np.array([8.907720e-04, 1.431623e-01, -2.656586e-03, 2.719059e-04, 1.664424e-04, -1.361674e-03, 1.187071e-03, 1.482207e-01, 6.100193e-03, 4.302233e-03, 5.587114e-05, -2.701891e-03])
DELTAS = [(1, -0.011), (1, 0.011), (7, -0.010), (7, 0.010), (0, 1.5e-4), (5, 2.4e-3)]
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
    kst = json.load(open(os.path.join(FIT, "kstage.json"), encoding="utf-8"))["Z"]["cells"]

    kt = json.load(open(os.path.join(FIT, "ktheta_full.json"), encoding="utf-8"))["res"]["Z"]
    t0json = json.load(open(os.path.join(FIT, "kbackend_theta0.json"), encoding="utf-8"))["cells"]["Z"]["moments"]
    kst = json.load(open(os.path.join(FIT, "kstage.json"), encoding="utf-8"))["Z"]["cells"]
    zuw = None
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
    for i, (k, dl) in enumerate(DELTAS):
        th["lin%d" % i] = E.theta_vec(k, dl); jb["lin%d" % i] = ["ATU.none.all"]
    th = {kk: (TREF.copy() if v is None else TREF + v) for kk, v in th.items()}
    tl("main: %d thetas around theta_ref" % len(th))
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
    jdump({"theta_ref": TREF.tolist(), "stride": 1, "n_rep": 1, "cells": {"Z": {"moments": cj(base), "meta": meta}}, "source": src}, "zt_theta0%s.json" % TAG)
    jdump({"theta_ref": TREF.tolist(), "stride": 1, "step_fraction": 0.01, "priors": E.PRIORS.tolist(),
           "res": {"Z": {"base": {str(c): {k: float(base[c][k]) for k in ("fw", "mean", "var", "charge", "n")} for c in CELLS}, "d": d,
                         "h": {str(k): float(H[k]) for k in range(12)}, "test_theta": tt.tolist(),
                         "L2_direct": {str(c): {k: float(direct[c][k]) for k in ("fw", "mean", "var", "charge", "n")} for c in CELLS},
                         "L2_abs_error": l2, "L3_step_ratio_median": l3, "d_half": d_half, "meta": meta}},
           "source": src}, "zt_ktheta%s.json" % TAG)
    jdump({"theta_ref": TREF.tolist(), "res": "Z", "theta0": cj(base), "d": d, "h": {str(k): float(H[k]) for k in range(12)}, "priors": E.PRIORS.tolist(),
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
    ex = {"theta_ref": TREF.tolist(), "cells": {}}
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
    lin = {}
    for i, (k, dl) in enumerate(DELTAS):
        ex_ = M("lin%d" % i, "ATU.none.all")
        rows = {}
        for c in CELLS:
            s_ = kst.get(str(c))
            if s_ is None:
                continue
            err = {"fw": base[c]["fw"] / np.sqrt(s_["data_window"]), "mean": s_["sd_mean"], "var": s_["sd_var"], "charge": float(np.sqrt(s_["sd_charge"]))}
            rows[str(c)] = {key: {"exact_minus_linear": ex_[c][key] - (base[c][key] + d[str(k)][str(c)][key] * dl)} for key in err}
            for key in err:
                rows[str(c)][key]["in_data_errors"] = rows[str(c)][key]["exact_minus_linear"] / err[key]
        lin["%s%+g" % (NAMES[k], dl)] = rows
    ex["linearity"] = lin
    jdump({"theta_ref": TREF.tolist(), "res": "Z", "deltas": [[k, dl] for k, dl in DELTAS], "cells": lin}, "linearity%s.json" % ("_smoke" if SMOKE else "_Z"))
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
