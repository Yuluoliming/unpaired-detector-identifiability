# -*- coding: utf-8 -*-
"""How much do delta, s, their errors and chi2 move when the minimiser's settings change?  (read-only use of the existing code.)
closure_param() is a parameterised copy of ho_fit.closure; with the default settings it must reproduce the stored closure exactly (E0).
Experiments (each cell of the listed configurations, variant N, plus V1 for the Z glob case and B for psi2S):
  E1 tight Nelder-Mead (xatol 1e-8, fatol 1e-10, maxiter 5000)
  E2 only the first start point of the five
  E3 initial simplex steps halved
  E4 six re-freeze rounds instead of three
  E5 start points shifted (+-3 in delta, 0.97 / 1.03 in s) instead of (+-8, 0.92 / 1.08)
usage: CUDA_VISIBLE_DEVICES=-1 python -B path_dependence.py   -> path_dependence.json
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import horev1_configs as C  # noqa: E402

sys.path.insert(0, C.NI_DIR)
import ni_fit as NF  # noqa: E402

HF = NF.HF
DB, SB = HF.DB, HF.SB


def closure_param(os_, ss, fe, fh, t2, poles, de, x, xatol=1e-4, fatol=1e-5, maxiter=500, starts=None, steps=(2.0, 0.02), rounds=3):
    f0 = HF.fit_fixed(os_, ss, fe, fh, t2, poles, de, x)
    var = f0["var"]

    def mk(var):
        def fn(v):
            if not (DB[0] <= v[0] <= DB[1] and SB[0] <= v[1] <= SB[1]):
                return 1e12
            return HF.chi2_at(os_, ss, fe, fh, poles, de, x, v[0] * 1e-4, v[1], var)
        return fn
    best = np.array([0.0, 1.0])
    for it in range(rounds):
        fn = mk(var)
        cands = []
        if starts is None:
            sts = ([best[0], best[1]], [best[0] + 8, best[1]], [best[0] - 8, best[1]], [best[0], best[1] * 0.92], [best[0], best[1] * 1.08])
        else:
            sts = [[best[0] + a, best[1] * b] for a, b in starts]
        for st in sts:
            st = np.array(st)
            r = minimize(fn, st, method="Nelder-Mead", options={"xatol": xatol, "fatol": fatol, "maxiter": maxiter,
                                                               "initial_simplex": np.array([st, st + [steps[0], 0.0], st + [0.0, steps[1]]])})
            cands.append((r.fun, r.x))
        best = min(cands, key=lambda t: t[0])[1]
        fb = HF.fit_fixed(os_, ss, fe, fh, t2, poles, de, x, best[0] * 1e-4, best[1], var=None)
        var = fb["var"]
    fn = mk(var)
    c0 = fn(best)
    out = {"delta1e4": float(best[0]), "s": float(best[1]), "chi2": c0,
           "at_bound": bool(min(best[0] - DB[0], DB[1] - best[0]) < 0.5 or min(best[1] - SB[0], SB[1] - best[1]) < 0.01)}
    hd, hs = 1.0, 0.01
    if out["at_bound"]:
        out.update({"err_delta1e4": float("nan"), "err_delta_cross": float("nan"), "err_s": float("nan"), "err_s_cross": float("nan")})
        return out
    fdd = (fn(best + [hd, 0]) - 2 * c0 + fn(best - [hd, 0])) / hd ** 2
    fss = (fn(best + [0, hs]) - 2 * c0 + fn(best - [0, hs])) / hs ** 2
    fds = (fn(best + [hd, hs]) - fn(best + [hd, -hs]) - fn(best + [-hd, hs]) + fn(best - [hd, hs])) / (4 * hd * hs)
    Hm = np.array([[fdd, fds], [fds, fss]]) / 2.0
    try:
        cov = np.linalg.inv(Hm)
        sd0, ss0 = np.sqrt(abs(cov[0, 0])), np.sqrt(abs(cov[1, 1]))
    except np.linalg.LinAlgError:
        sd0, ss0 = 3.0, 0.03
    sd0, ss0 = min(sd0, 15.0), min(ss0, 0.15)

    def prof(which, centre, scale):
        lo_, hi_ = (DB if which == 0 else SB)
        grid = np.clip(centre + scale * np.linspace(-4, 4, 25), lo_, hi_)
        vals = []
        for g in grid:
            if which == 0:
                inner = minimize_scalar(lambda t: fn(np.array([g, t])), bounds=SB, method="bounded", options={"xatol": 1e-5})
            else:
                inner = minimize_scalar(lambda t: fn(np.array([t, g])), bounds=DB, method="bounded", options={"xatol": 1e-4})
            vals.append(inner.fun)
        vals = np.array(vals) - min(c0, min(vals))
        sel = vals < 6.0
        if sel.sum() >= 3:
            a = np.polyfit(grid[sel] - centre, vals[sel], 2)
            err = float(1.0 / np.sqrt(a[0])) if a[0] > 0 else float("nan")
        else:
            err = float("nan")
        lo = np.interp(1.0, vals[:13][::-1], grid[:13][::-1]) if vals[0] > 1 else float("nan")
        hi = np.interp(1.0, vals[12:], grid[12:]) if vals[-1] > 1 else float("nan")
        return err, float(0.5 * (hi - lo))

    out["err_delta1e4"], out["err_delta_cross"] = prof(0, best[0], sd0)
    out["err_s"], out["err_s_cross"] = prof(1, best[1], ss0)
    return out


EXPS = {"E0": {}, "E1": {"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000}, "E2": {"starts": [(0.0, 1.0)]}, "E3": {"steps": (1.0, 0.01)}, "E4": {"rounds": 6},
        "E5": {"starts": [(0.0, 1.0), (3.0, 1.0), (-3.0, 1.0), (0.0, 0.97), (0.0, 1.03)]}}


def job(task):
    cid, v, c, os_, ss, fe, T, T2, poles, de, x = task
    return cid, v, c, {e: closure_param(os_, ss, fe, T, T2, poles, de, x, **kw) for e, kw in EXPS.items()}


def main():
    t0 = time.time()
    files = {"ni": np.load(os.path.join(C.PAYLOAD, "inputs", "ni_data.npz")), "gi": np.load(os.path.join(C.PAYLOAD, "inputs", "gi_data.npz"))}

    def load_model(line):
        z = np.load(os.path.join(C.PAYLOAD, "inputs", "templates_%s.npz" % line))
        return {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}
    M = {l: load_model(l) for l in ("Jpsi", "psi2S", "Y1S", "Y2S", "Y3S", "Z")}
    pick = {"A1": ["N", "B"], "A2": ["N", "B", "V1p"], "A3": ["N"], "A4": ["N"], "B4": ["N", "V1"], "B5": ["N"], "B6": ["V1"]}
    ref = json.load(open(os.path.join(HERE, "reference_results.json")))
    tasks = []
    for cid, name, reg, (fk, ok, sk), wt, rv, vs, legacy, lf in C.CONFIGS:
        if cid not in pick:
            continue
        B = NF.build(reg, vs, wt, rv, files[fk][ok], files[fk][sk], M)
        for c, d in B["cells"].items():
            for v in pick[cid]:
                tasks.append((cid, v, c, d["os"], d["ss"], B["fe"], d["T"][v], d["T2"][v], d["poles"], B["de"], B["x"]))
    print(len(tasks), "cell fits x", len(EXPS), "settings", flush=True)
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for cid, v, c, res in ex.map(job, tasks):
            r0 = ref["configurations"][cid]["variants"][v]["cells"][str(c)]
            rows.append({"config": cid, "variant": v, "cell": c, "ref": {k: r0[k] for k in ("delta1e4", "s", "chi2", "err_delta1e4", "err_s", "at_bound")}, "exps": res})
    fin = lambda a: a is not None and np.isfinite(a)
    summ = {}
    for e in EXPS:
        a = {"dd_err": [], "ds_err": [], "dd_abs": [], "ds_abs": [], "chi2": [], "err_d_rel": [], "err_s_rel": [], "flag_changes": 0, "nan_pattern_changes": 0, "e0_exact": True}
        for r in rows:
            x, b = r["exps"][e], r["exps"]["E0"]
            a["dd_abs"].append(abs(x["delta1e4"] - b["delta1e4"])), a["ds_abs"].append(abs(x["s"] - b["s"])), a["chi2"].append(abs(x["chi2"] - b["chi2"]))
            if fin(b["err_delta1e4"]) and fin(b["err_s"]):
                a["dd_err"].append(abs(x["delta1e4"] - b["delta1e4"]) / b["err_delta1e4"]), a["ds_err"].append(abs(x["s"] - b["s"]) / b["err_s"])
                if fin(x["err_delta1e4"]) and fin(x["err_s"]):
                    a["err_d_rel"].append(abs(x["err_delta1e4"] - b["err_delta1e4"]) / b["err_delta1e4"]), a["err_s_rel"].append(abs(x["err_s"] - b["err_s"]) / b["err_s"])
            a["flag_changes"] += int(x["at_bound"] != b["at_bound"])
            a["nan_pattern_changes"] += int((fin(x["err_delta1e4"]) and fin(x["err_s"])) != (fin(b["err_delta1e4"]) and fin(b["err_s"])))
            if e == "E0":
                rr = r["ref"]
                same = (b["delta1e4"] == rr["delta1e4"] and b["s"] == rr["s"] and b["chi2"] == rr["chi2"])
                a["e0_exact"] &= bool(same)
        summ[e] = {k: (max(v) if isinstance(v, list) and v else v) for k, v in a.items()}
        summ[e]["n_cells"] = len(rows)
    json.dump({"summary_over_well_determined_cells_for_errors": summ, "rows": rows}, open(os.path.join(HERE, "path_dependence.json"), "w"), indent=1, default=float)
    for e, s in summ.items():
        print(e, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()})
    print("wall %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
