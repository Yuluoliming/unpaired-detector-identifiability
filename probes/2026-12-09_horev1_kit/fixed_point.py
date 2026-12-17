# -*- coding: utf-8 -*-
"""Closure fit with the variance re-freeze iterated to a fixed point (read-only use of the existing code).
fp_closure() is ho_fit.closure with (a) the number of re-freeze rounds a parameter and (b) an optional stop test: after round r>=2 stop when
delta and s both moved by < tol (1e-3) of their Hessian errors (same finite-difference Hessian as the closure's, evaluated at the round's best
point with the round's frozen variance) between round r-1 and r.  Everything else (starts, simplex, options, bounds, errors) is the closure's.
Known answer (stated before running): mode 'k3' = cap 3 rounds, stop test off  ->  identical to reference_results.json (largest difference 0.0).
usage: CUDA_VISIBLE_DEVICES=-1 python -B fixed_point.py k3|fp     (4 processes)
"""
import json, os, sys, time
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
TOL, CAP = 1e-3, 40


def hess_err(fn, best):
    c0 = fn(best); hd, hs = 1.0, 0.01
    fdd = (fn(best + [hd, 0]) - 2 * c0 + fn(best - [hd, 0])) / hd ** 2
    fss = (fn(best + [0, hs]) - 2 * c0 + fn(best - [0, hs])) / hs ** 2
    fds = (fn(best + [hd, hs]) - fn(best + [hd, -hs]) - fn(best + [-hd, hs]) + fn(best - [hd, hs])) / (4 * hd * hs)
    Hm = np.array([[fdd, fds], [fds, fss]]) / 2.0
    try:
        cov = np.linalg.inv(Hm); sd0, ss0 = np.sqrt(abs(cov[0, 0])), np.sqrt(abs(cov[1, 1]))
    except np.linalg.LinAlgError:
        sd0, ss0 = 3.0, 0.03
    return min(sd0, 15.0), min(ss0, 0.15)


def fp_closure(os_, ss, fe, fh, t2, poles, de, x, cap, stop):
    f0 = HF.fit_fixed(os_, ss, fe, fh, t2, poles, de, x)
    var = f0["var"]

    def mk(var):
        def fn(v):
            if not (DB[0] <= v[0] <= DB[1] and SB[0] <= v[1] <= SB[1]):
                return 1e12
            return HF.chi2_at(os_, ss, fe, fh, poles, de, x, v[0] * 1e-4, v[1], var)
        return fn
    best = np.array([0.0, 1.0]); hist = []; rounds = 0; converged = False
    for it in range(cap):
        fn = mk(var); cands = []
        for st in ([best[0], best[1]], [best[0] + 8, best[1]], [best[0] - 8, best[1]], [best[0], best[1] * 0.92], [best[0], best[1] * 1.08]):
            st = np.array(st)
            r = minimize(fn, st, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 500,
                                                               "initial_simplex": np.array([st, st + [2.0, 0.0], st + [0.0, 0.02]])})
            cands.append((r.fun, r.x))
        prev = best.copy()
        best = min(cands, key=lambda t: t[0])[1]
        rounds = it + 1
        if stop:
            sd, sg = hess_err(fn, best)
            hist.append([float(best[0]), float(best[1]), float(sd), float(sg)])
            if it >= 1 and abs(best[0] - prev[0]) < TOL * sd and abs(best[1] - prev[1]) < TOL * sg:
                converged = True   # stop: the frozen variance at the new best is not re-computed (the fixed point is the best of this round)
                break
        fb = HF.fit_fixed(os_, ss, fe, fh, t2, poles, de, x, best[0] * 1e-4, best[1], var=None)
        var = fb["var"]
    # the final variance: re-frozen at the best (as after the last round of the closure)
    if stop and converged:
        fb = HF.fit_fixed(os_, ss, fe, fh, t2, poles, de, x, best[0] * 1e-4, best[1], var=None)
        var = fb["var"]
    fn = mk(var); c0 = fn(best)
    out = {"delta1e4": float(best[0]), "s": float(best[1]), "chi2": c0, "rounds": rounds, "converged": bool(converged) if stop else None,
           "at_bound": bool(min(best[0] - DB[0], DB[1] - best[0]) < 0.5 or min(best[1] - SB[0], SB[1] - best[1]) < 0.01)}
    if stop and not converged:
        h = np.array(hist[-10:]); dd, ds = np.diff(h[:, 0]), np.diff(h[:, 1])
        def kind(d, sc):
            u = d / sc[1:]
            if np.sum(np.abs(u) > 1e-3) == 0: return "still"
            sg = np.sign(u[np.abs(u) > 1e-3]); flips = np.sum(sg[1:] != sg[:-1])
            return "oscillates" if flips >= 0.5 * (len(sg) - 1) else "drifts"
        out["not_converged_kind"] = {"delta": kind(dd, h[:, 2]), "s": kind(ds, h[:, 3]),
                                     "last_changes_in_errors": [float(dd[-1] / h[-1, 2]), float(ds[-1] / h[-1, 3])]}
    if out["at_bound"]:
        out.update({"err_delta1e4": float("nan"), "err_delta_cross": float("nan"), "err_s": float("nan"), "err_s_cross": float("nan")})
        return out
    sd0, ss0 = hess_err(fn, best)

    def prof(which, centre, scale):
        lo_, hi_ = (DB if which == 0 else SB)
        grid = np.clip(centre + scale * np.linspace(-4, 4, 25), lo_, hi_); vals = []
        for g in grid:
            if which == 0:
                inner = minimize_scalar(lambda t: fn(np.array([g, t])), bounds=SB, method="bounded", options={"xatol": 1e-5})
            else:
                inner = minimize_scalar(lambda t: fn(np.array([t, g])), bounds=DB, method="bounded", options={"xatol": 1e-4})
            vals.append(inner.fun)
        vals = np.array(vals) - min(c0, min(vals)); sel = vals < 6.0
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


def work(task):
    cid, c, os_, ss, fe, T, T2, poles, de, x, cap, stop = task
    return cid, c, {v: fp_closure(os_, ss, fe, T[v], T2[v], poles, de, x, cap, stop) for v in T}


def main(mode):
    cap, stop = (3, False) if mode == "k3" else (CAP, True)
    t0 = time.time()
    files = {"ni": np.load(os.path.join(C.PAYLOAD, "inputs", "ni_data.npz")), "gi": np.load(os.path.join(C.PAYLOAD, "inputs", "gi_data.npz"))}
    M = {}
    for l in ("Jpsi", "psi2S", "Y1S", "Y2S", "Y3S", "Z"):
        z = np.load(os.path.join(C.PAYLOAD, "inputs", "templates_%s.npz" % l))
        M[l] = {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}
    tasks = []
    for cid, name, reg, (fk, ok, sk), wt, ref, vs, legacy, lf in C.CONFIGS:
        B = NF.build(reg, vs, wt, ref, files[fk][ok], files[fk][sk], M)
        for c, d in B["cells"].items():
            tasks.append((cid, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"], cap, stop))
    got = {}
    with ProcessPoolExecutor(4) as ex:
        for cid, c, out in ex.map(work, tasks, chunksize=1):
            got.setdefault(cid, {})[c] = out
    res = {"mode": mode, "cap": cap, "stop_test": stop, "tol_in_errors": TOL if stop else None, "configurations": {}}
    for cid, name, reg, src, wt, ref, vs, legacy, lf in C.CONFIGS:
        cells = got[cid]
        fin = lambda r: np.isfinite(r["err_delta1e4"]) and np.isfinite(r["err_s"])
        excl = sorted({str(c) for v in vs for c in cells if cells[c][v]["at_bound"] or not fin(cells[c][v])}, key=int)
        rv = {}
        for v in vs:
            use = [c for c in cells if str(c) not in excl]
            rv[v] = {"cells": {str(c): cells[c][v] for c in cells},
                     "combined_delta1e4": HF.combine([cells[c][v]["delta1e4"] for c in use], [cells[c][v]["err_delta1e4"] for c in use]),
                     "combined_s": HF.combine([cells[c][v]["s"] for c in use], [cells[c][v]["err_s"] for c in use])}
        res["configurations"][cid] = {"name": name, "excluded_cells": excl, "variants": rv}
    res["wall_s"] = time.time() - t0
    fn = "fixed_point_k3_check.json" if mode == "k3" else "fixed_point_raw.json"
    json.dump(res, open(os.path.join(HERE, fn), "w"), indent=1, default=lambda o: None if not np.isfinite(o) else float(o))
    print(mode, "wall %.0f s" % res["wall_s"])


if __name__ == "__main__":
    main(sys.argv[1])
