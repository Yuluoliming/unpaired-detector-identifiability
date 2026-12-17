# -*- coding: utf-8 -*-
"""Quadratic background factor in the spectrum fit (probe; exploratory; one implementation; CPU only).

Label: probe; exploratory numbers, not results.  Predictions and known answers: PREDICTIONS.md (written before the run, not edited).
Everything of the present fit is imported and used unchanged (gi_fit -> ni_fit.build, ho_fit.closure / combine); only the linear
solve and the fixed fit are replaced, inside the worker processes, by versions with  k0 + k1 x + k2 x^2  (same weights, same two-pass
variance, same bounds DB, SB, same Nelder-Mead starts, same errors as ho_fit.closure).  Pair-pT weights of the Upsilon templates are
those of the stored straight-line build (they are NOT refitted with the quadratic factor).
usage: python -B qbg_fit.py [gate|all]
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
GI = os.path.join(PROBES, "2026-12-09_global_track_rule", "interp")
sys.path.insert(0, GI)
import gi_fit as G  # noqa: E402  (its module-level code only reads environment variables)

NF, HF, H = G.NF, G.HF, G.H
TAG = "_p1"
VAR = "N"
NAMES = ["psi2S|rule, SS all", "Ups|glob, SS all|weighted, reference N", "Ups|glob|weighted, reference N",
         "Jpsi|rule, SS all", "Z|glob, SS all"]
STORED = json.load(open(os.path.join(GI, "gi_fit_results_p1.json"), encoding="utf-8"))["configurations"]
_SOLVE0, _FIT0 = HF.solve, HF.fit_fixed
K2FIX = [None]          # None: k2 free; a number: k2 fixed to it (KB2)


def solve_q(os_, ss, tm, var, x):
    """Weighted linear solve for N_l, k0, k1, k2 (same scaling and lstsq as ho_fit.solve).  Returns p (L+3), mu."""
    L = tm.shape[0]
    cols = np.vstack([tm, ss[None, :], (ss * x)[None, :], (ss * x * x)[None, :]])
    sw = 1.0 / np.sqrt(var)
    y = os_.copy()
    if K2FIX[0] is not None:
        y = y - K2FIX[0] * cols[-1]
        use = np.arange(cols.shape[0] - 1)
    else:
        use = np.arange(cols.shape[0])
    A = (cols[use] * sw).T
    sc = np.sqrt((A * A).sum(axis=0))
    sc[sc == 0] = 1.0
    q = np.linalg.lstsq(A / sc, y * sw, rcond=None)[0] / sc
    p = np.zeros(cols.shape[0])
    p[use] = q
    if K2FIX[0] is not None:
        p[-1] = K2FIX[0]
    return p, cols.T @ p


def fit_fixed_q(os_, ss, fe, fh, t2, poles, de, x, d=0.0, s=1.0, var=None):
    L = fh.shape[0]
    tm = np.vstack([HF.morph(fe, fh[l], poles[l], d, s, de) for l in range(L)])
    kf = lambda p: p[L] + p[L + 1] * x + p[L + 2] * x * x
    if var is None:
        v = np.maximum(os_, 1.0)
        for _ in range(2):
            p, mu = solve_q(os_, ss, tm, v, x)
            k = kf(p)
            v = np.maximum(mu, 1.0) + k * k * ss + (p[:L, None] ** 2 * t2).sum(axis=0)
        var_out = v
    else:
        var_out = var
        p, mu = solve_q(os_, ss, tm, var, x)
    r = (os_ - mu) / np.sqrt(var_out)
    k = kf(p)
    return {"chi2": float((r * r).sum()), "p": p, "mu": mu, "var": var_out, "bkg": k * ss, "tm": tm}


def set_mode(quad, k2fix=None):
    K2FIX[0] = k2fix
    HF.solve, HF.fit_fixed = (solve_q, fit_fixed_q) if quad else (_SOLVE0, _FIT0)


def k2_info(os_, ss, fe, T, T2, poles, de, x, d, s, fixk2):
    """k2, its error (weighted-LS covariance at the final variance) for the quadratic fit at (d, s)."""
    set_mode(True, fixk2)
    L = T.shape[0]
    f = fit_fixed_q(os_, ss, fe, T, T2, poles, de, x, d * 1e-4, s, var=None)
    tm, var = f["tm"], f["var"]
    cols = np.vstack([tm, ss[None, :], (ss * x)[None, :], (ss * x * x)[None, :]])
    A = (cols / np.sqrt(var)).T
    try:
        cov = np.linalg.inv(A.T @ A)
        e = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        e = np.full(L + 3, np.nan)
    return {"k0": float(f["p"][L]), "k1": float(f["p"][L + 1]), "k2": float(f["p"][L + 2]), "err_k0": float(e[L]), "err_k1": float(e[L + 1]),
            "err_k2": float(e[L + 2])}


def one(mode, os_, ss, fe, T, T2, poles, de, x):
    """mode: line | quad | quad0 (k2 fixed to 0).  Returns the stored-style dict plus k's."""
    L = T.shape[0]
    quad = mode != "line"
    set_mode(quad, 0.0 if mode == "quad0" else None)
    f0 = HF.fit_fixed(os_, ss, fe, T, T2, poles, de, x)
    cl = HF.closure(os_, ss, fe, T, T2, poles, de, x)
    npar = L + (2 if mode in ("line", "quad0") else 3)
    out = {"fixed_chi2": f0["chi2"], "fixed_ndf": int(os_.size - npar), "n_data": float(os_.sum()), **cl, "closure_ndf": int(os_.size - npar - 2)}
    if quad:
        out.update({"fixed_k": {kk: float(v) for kk, v in zip(("k0", "k1", "k2"), f0["p"][L:L + 3])}})
        if not cl["at_bound"]:
            out.update(k2_info(os_, ss, fe, T, T2, poles, de, x, cl["delta1e4"], cl["s"], 0.0 if mode == "quad0" else None))
    set_mode(False)
    return out


def work(task):
    name, c, os_, ss, fe, T, T2, poles, de, x, gate = task
    out = {}
    if gate:
        out["line"] = one("line", os_, ss, fe, T, T2, poles, de, x)
        out["quad0"] = one("quad0", os_, ss, fe, T, T2, poles, de, x)
        # KB3: Asimov spectrum = straight-line model at its fitted (delta, s), no noise
        ln = out["line"]
        set_mode(False)
        fa = HF.fit_fixed(os_, ss, fe, T, T2, poles, de, x, ln["delta1e4"] * 1e-4, ln["s"], var=None)
        pseudo = fa["mu"].copy()
        out["asimov_line"] = one("line", pseudo, ss, fe, T, T2, poles, de, x)
        out["asimov_quad"] = one("quad", pseudo, ss, fe, T, T2, poles, de, x)
    else:
        out["quad"] = one("quad", os_, ss, fe, T, T2, poles, de, x)
        out["line"] = one("line", os_, ss, fe, T, T2, poles, de, x)
    return name, c, out


def load_M():
    M = {}
    for l in ["Jpsi", "psi2S", "Y1S", "Y2S", "Y3S", "Z"]:
        z = np.load(os.path.join(G.NEWCACHE, "gi_%s%s.npz" % (l, TAG)))
        M[l] = {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}
    return M


def configs():
    D = dict(np.load(os.path.join(G.NI_DIR, "ni_data.npz")))
    Gd = dict(np.load(os.path.join(GI, "gi_data.npz")))
    M = load_M()
    out = {}
    for name in NAMES:
        reg = name.split("|")[0]
        if reg in ("Jpsi", "psi2S"):
            osd, ssd, wt, ref = D[reg + "_os"], D[reg + "_ss_all"], False, None
        else:
            dn = "glob, SS all" if "SS all" in name else "glob"
            r = {"Ups": "Ups", "Z": "Z"}[reg]
            osd, ssd = Gd[r + "_os_glob"], Gd[r + "_ss_all" if dn == "glob, SS all" else r + "_ss_glob"]
            wt, ref = (reg == "Ups"), ("N" if reg == "Ups" else None)
        B = NF.build(reg, [VAR], wt, ref, osd, ssd, M)
        out[name] = B
    return out


def stored_var(name):
    return STORED[name]["variants"][VAR]["cells"]


def combine_cells(rc, key_d, key_e, use):
    return HF.combine([rc[k][key_d] for k in use], [rc[k][key_e] for k in use])


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    B = configs()
    res = {"label": "probe; exploratory; one implementation", "tag": TAG, "variant": VAR, "configurations": {}}

    def run(gate):
        tasks = []
        for name, b in B.items():
            for c, d in b["cells"].items():
                tasks.append((name, c, d["os"], d["ss"], b["fe"], d["T"][VAR], d["T2"][VAR], d["poles"], b["de"], b["x"], gate))
        got = {}
        with ProcessPoolExecutor(8) as ex:
            for name, c, out in ex.map(work, tasks):
                got.setdefault(name, {})[c] = out
        return got

    # ---------------------------------------------------------------- gate: KB1, KB2, KB3
    g = run(True)
    kb = {"KB1": {"per_config": {}}, "KB2": {"per_config": {}}, "KB3": {"per_config": {}}}
    allv = {"KB1": [], "KB2": [], "KB3": []}
    for name, cells in g.items():
        st = stored_var(name)
        a = {"max_abs_delta": 0.0, "max_abs_s": 0.0, "max_abs_chi2": 0.0}
        b = {"max_abs_delta": 0.0, "max_abs_s": 0.0}
        c3 = {"max_abs_delta": 0.0, "max_abs_s": 0.0, "max_abs_k2_over_err": 0.0}
        for c, o in cells.items():
            s_ = st[str(c)]
            a["max_abs_delta"] = max(a["max_abs_delta"], abs(o["line"]["delta1e4"] - s_["delta1e4"]))
            a["max_abs_s"] = max(a["max_abs_s"], abs(o["line"]["s"] - s_["s"]))
            a["max_abs_chi2"] = max(a["max_abs_chi2"], abs(o["line"]["chi2"] - s_["chi2"]))
            b["max_abs_delta"] = max(b["max_abs_delta"], abs(o["quad0"]["delta1e4"] - o["line"]["delta1e4"]))
            b["max_abs_s"] = max(b["max_abs_s"], abs(o["quad0"]["s"] - o["line"]["s"]))
            al, aq = o["asimov_line"], o["asimov_quad"]
            c3["max_abs_delta"] = max(c3["max_abs_delta"], abs(aq["delta1e4"] - al["delta1e4"]))
            c3["max_abs_s"] = max(c3["max_abs_s"], abs(aq["s"] - al["s"]))
            if "k2" in aq and np.isfinite(aq.get("err_k2", np.nan)):
                c3["max_abs_k2_over_err"] = max(c3["max_abs_k2_over_err"], abs(aq["k2"]) / aq["err_k2"])
            else:
                c3["max_abs_k2_over_err"] = float("nan")
        kb["KB1"]["per_config"][name], kb["KB2"]["per_config"][name], kb["KB3"]["per_config"][name] = a, b, c3
        kb["KB1"]["per_config"][name]["pass"] = bool(a["max_abs_delta"] < 1e-6 and a["max_abs_s"] < 1e-6)
        kb["KB2"]["per_config"][name]["pass"] = bool(b["max_abs_delta"] < 1e-6 and b["max_abs_s"] < 1e-6)
        kb["KB3"]["per_config"][name]["pass"] = bool(c3["max_abs_delta"] < 1e-6 and c3["max_abs_s"] < 1e-6 and c3["max_abs_k2_over_err"] < 1e-6)
        kb["KB3"]["per_config"][name]["pass_KB3prime"] = bool(c3["max_abs_delta"] < 1e-3 and c3["max_abs_s"] < 1e-5 and c3["max_abs_k2_over_err"] < 1e-3)
    kb["KB3"]["pass_KB3prime"] = all(v["pass_KB3prime"] for v in kb["KB3"]["per_config"].values())
    for k in kb:
        kb[k]["pass"] = all(v["pass"] for v in kb[k]["per_config"].values())
        print(k, "PASS" if kb[k]["pass"] else "FAIL", json.dumps(kb[k]["per_config"], default=float), flush=True)
    res["known_answers"] = kb
    res["gate_cells"] = {n: {str(c): o for c, o in cells.items()} for n, cells in g.items()}
    json.dump(res, open(os.path.join(HERE, "quadratic_background_gate_rerun.json"), "w", encoding="utf-8"), indent=1, default=float)
    if stage == "gate" or not (kb["KB1"]["pass"] and kb["KB2"]["pass"] and kb["KB3"]["pass_KB3prime"]):
        print("gate done (%s) %.0f s" % ("all pass" if all(kb[k]["pass"] for k in kb) else "FAILED: stop", time.time() - t0))
        return

    # ---------------------------------------------------------------- readings
    got = run(False)
    for name, cells in got.items():
        st = STORED[name]
        cl, cq = {str(c): cells[c]["line"] for c in cells}, {str(c): cells[c]["quad"] for c in cells}
        bad = lambda r: r["at_bound"] or not np.isfinite(r["err_delta1e4"]) or not np.isfinite(r["err_s"])
        excl_line = set(st["excluded_cells"])
        excl_all = sorted(excl_line | {k for k in cq if bad(cq[k])} | {k for k in cl if bad(cl[k])}, key=int)
        use = [k for k in cq if k not in excl_all]
        sets = {"stored_excluded_plus_quad_bound": use, "stored_excluded_only": [k for k in cl if k not in excl_line and not bad(cl[k]) and not bad(cq[k])]}
        if name.startswith("psi2S"):
            sets["judged_cells_2_3_7_8_12_13"] = [k for k in ("2", "3", "7", "8", "12", "13") if k not in excl_all]
        comb = {}
        for sn, uu in sets.items():
            r = {}
            for fn_, rc in (("line", cl), ("quad", cq)):
                r[fn_] = {"cells": uu, "delta1e4": combine_cells(rc, "delta1e4", "err_delta1e4", uu), "s": combine_cells(rc, "s", "err_s", uu),
                          "sum_closure_chi2": float(sum(rc[k]["chi2"] for k in uu)), "sum_fixed_chi2": float(sum(rc[k]["fixed_chi2"] for k in uu))}
            r["shift_delta1e4"] = r["quad"]["delta1e4"]["mean"] - r["line"]["delta1e4"]["mean"]
            r["shift_s"] = r["quad"]["s"]["mean"] - r["line"]["s"]["mean"]
            r["d_closure_chi2"] = r["quad"]["sum_closure_chi2"] - r["line"]["sum_closure_chi2"]
            r["d_fixed_chi2"] = r["quad"]["sum_fixed_chi2"] - r["line"]["sum_fixed_chi2"]
            r["n_cells"] = len(uu)
            r["err_ratio_delta"] = r["quad"]["delta1e4"]["err"] / r["line"]["delta1e4"]["err"]
            r["err_ratio_s"] = r["quad"]["s"]["err"] / r["line"]["s"]["err"]
            comb[sn] = r
        res["configurations"][name] = {"stored_excluded": sorted(excl_line, key=int), "excluded_used": excl_all, "line_cells": cl, "quad_cells": cq, "combined": comb}
        r = comb["stored_excluded_plus_quad_bound"]
        print("%-42s n=%d  d(delta)=%+.3f  d(s)=%+.4f  line %+.2f+-%.2f / %.4f+-%.4f  quad %+.2f+-%.2f / %.4f+-%.4f  dchi2(closure)=%+.1f dchi2(fixed)=%+.1f" % (
            name, r["n_cells"], r["shift_delta1e4"], r["shift_s"], r["line"]["delta1e4"]["mean"], r["line"]["delta1e4"]["err"], r["line"]["s"]["mean"],
            r["line"]["s"]["err"], r["quad"]["delta1e4"]["mean"], r["quad"]["delta1e4"]["err"], r["quad"]["s"]["mean"], r["quad"]["s"]["err"],
            r["d_closure_chi2"], r["d_fixed_chi2"]), flush=True)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(os.path.join(HERE, "quadratic_background.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
