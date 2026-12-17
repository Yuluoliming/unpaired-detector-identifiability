# -*- coding: utf-8 -*-
"""Library of the Upsilon-offset probe (probe; one implementation; sandbox numbers).

Copies, with the options this probe needs, of ni_fit.build (templates, pair-pT weights) and of ho_fit's fixed and
closure fits.  With no option the copies do exactly what the stored fit did (known answer U0 checks it).
Nothing in the existing probe folders is modified; they are imported.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
NI_DIR = os.path.join(PROBES, "2026-12-04_network_interpolation")
HO_DIR = os.path.join(PROBES, "2026-12-03_heldout_interpolation")
CACHE_NI = "D:/otus_program_data/probe_cache/network_interpolation_2026-12-04"
CACHE_UO = "D:/otus_program_data/probe_cache/upsilon_offset_2026-12-08"
for _p in (HO_DIR,):
    if _p not in sys.path:
        sys.path.insert(0, _p)
for _k in ("HO_SMOKE", "HO_CENTRED", "HO_NOWEIGHT"):
    os.environ.pop(_k, None)
import ho_common as H  # noqa: E402
import ho_fit as HF  # noqa: E402

_SOLVE0, _FIT0 = HF.solve, HF.fit_fixed
UPS = ["Y1S", "Y2S", "Y3S"]
POLE = H.POLES
CELLS = H.ONIA_CELLS
DB, SB = HF.DB, HF.SB


# ------------------------------------------------------------------ inputs
def load_model(line):
    z = np.load(os.path.join(CACHE_NI, "ni_%s.npz" % line))
    return {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}


def load_M(lines=UPS):
    return {l: load_model(l) for l in lines}


def stored_fit():
    return json.load(open(os.path.join(NI_DIR, "ni_fit_results.json"), encoding="utf-8"))


def stored_curves():
    return np.load(os.path.join(NI_DIR, "ni_fit_curves.npz"))


# ------------------------------------------------------------------ fit with k quadratic in x
def solve_q(os_, ss, tm, var, x):
    cols = np.vstack([tm, ss[None, :], (ss * x)[None, :], (ss * x * x)[None, :]])
    sw = 1.0 / np.sqrt(var)
    A = (cols * sw).T
    y = os_ * sw
    sc = np.sqrt((A * A).sum(axis=0))
    sc[sc == 0] = 1.0
    p = np.linalg.lstsq(A / sc, y, rcond=None)[0] / sc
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


def set_fit_mode(quad):
    """Patch ho_fit's module-level solve / fit_fixed (used by HF.closure) for this process."""
    HF.solve, HF.fit_fixed = (solve_q, fit_fixed_q) if quad else (_SOLVE0, _FIT0)


# ------------------------------------------------------------------ templates and pair-pT weights
def build2(lines, osd, ssd, M, fitfn=None, binsel=None, dk=1, ref="N", hov=None, cells_use=CELLS, region="Ups", weight_pt=True):
    """ni_fit.build for one variant ('N' unless hov gives the histograms), with options:
    lines   the lines in the fit;  fitfn  fit used in the pair-pT weighting;  binsel (i0, i1)  keep data bins i0..i1-1 of the
    (rebinned) grid;  dk  data bin width multiplier (templates rebinned by 5 dk);  hov  {line: array [2, ncell, NPT, nfine]}
    replacing M[line]['h'][ref];  region 'Ups' | 'Jpsi' ...;  weight_pt False: no pair-pT weighting (the charmonium fits)."""
    fitfn = fitfn or _FIT0
    ed0, fe = H.edges(region), H.edges(region, fine=True)
    ed = ed0[::dk]
    i0, i1 = binsel if binsel is not None else (0, ed.size - 1)
    edg = ed[i0:i1 + 1]
    nb = i1 - i0
    centres = 0.5 * (edg[1:] + edg[:-1])
    x = (centres - 0.5 * (edg[0] + edg[-1])) / (0.5 * (edg[-1] - edg[0]))
    rbd = lambda a: a.reshape(a.shape[:-1] + (-1, dk)).sum(axis=-1)[..., i0:i1]
    rbt = lambda a: HF.rebin(a, 5 * dk)[..., i0:i1]
    out = {"cells": {}, "de": edg, "x": x, "centres": centres, "fe": fe, "lines": list(lines)}
    for c in cells_use:
        ic = {l: M[l]["cells"].index(c) for l in lines}
        os3, ss3 = rbd(osd[c]), rbd(ssd[c])
        os_, ss = os3.sum(axis=0), ss3.sum(axis=0)
        src = lambda l: (hov[l] if (hov is not None and l in hov) else M[l]["h"][ref])
        h2 = {l: src(l)[0][ic[l]] for l in lines}
        w2 = {l: src(l)[1][ic[l]] for l in lines}
        poles = [POLE[l] for l in lines]
        fw = {l: np.ones(H.NPT) for l in lines}
        info = {}
        for _ in range(2 if weight_pt else 0):
            fh = np.vstack([(h2[l] * fw[l][:, None]).sum(axis=0) for l in lines])
            tot = fh.sum(axis=1)
            if (tot <= 0).any():
                break
            fhn = fh / tot[:, None]
            f1 = fitfn(os_, ss, fe, fhn, np.zeros((len(lines), nb)), poles, edg, x)
            p, L = f1["p"], len(lines)
            kk = p[L] + p[L + 1] * x + (p[L + 2] * x * x if p.size > L + 2 else 0.0)
            for li, l in enumerate(lines):
                sg = HF.sigma68(fe, fhn[li])
                inw = np.abs(centres - POLE[l]) < 2.0 * sg
                if inw.sum() < 2:
                    continue
                Bw = float((kk * ss)[inw].sum())
                ssw = ss3[:, inw].sum(axis=1)
                bkg = Bw * ssw / max(ssw.sum(), 1e-9)
                leak = np.zeros(H.NPT)
                for lj, l2 in enumerate(lines):
                    if lj == li:
                        continue
                    hh = h2[l2] * fw[l2][:, None]
                    leak += p[lj] * rbt(hh)[:, inw].sum(axis=1) / hh.sum()
                sig = np.clip(os3[:, inw].sum(axis=1) - bkg - leak, 0.0, None)
                mod = rbt(h2[l])[:, inw].sum(axis=1)
                if sig.sum() <= 0 or mod.sum() <= 0:
                    continue
                fw[l] = np.where(mod > 0, (sig / sig.sum()) / np.where(mod > 0, mod / mod.sum(), 1.0), 0.0)
                info["sigma68_" + l] = float(sg)
        fh = np.vstack([(h2[l] * fw[l][:, None]).sum(axis=0) for l in lines])
        f2 = np.vstack([(w2[l] * (fw[l] ** 2)[:, None]).sum(axis=0) for l in lines])
        tot = fh.sum(axis=1)
        out["cells"][c] = {"os": os_, "ss": ss, "T": fh / tot[:, None], "T2": rbt(f2) / (tot[:, None] ** 2), "poles": poles,
                           "fw": {l: fw[l].tolist() for l in lines}, "info": info}
    return out


# ------------------------------------------------------------------ closure variants
def closure_sfix(os_, ss, fe, fh, t2, poles, de, x):
    """delta only, s = 1 (test U3d).  Variance re-frozen twice as in HF.closure; error from the curvature (delta only)."""
    f0 = HF.fit_fixed(os_, ss, fe, fh, t2, poles, de, x)
    var = f0["var"]
    best = 0.0
    for _ in range(3):
        fn = lambda d, v=var: HF.chi2_at(os_, ss, fe, fh, poles, de, x, d * 1e-4, 1.0, v)
        best = minimize_scalar(fn, bounds=DB, method="bounded", options={"xatol": 1e-6}).x
        var = HF.fit_fixed(os_, ss, fe, fh, t2, poles, de, x, best * 1e-4, 1.0, var=None)["var"]
    fn = lambda d: HF.chi2_at(os_, ss, fe, fh, poles, de, x, d * 1e-4, 1.0, var)
    c0, h = fn(best), 0.5
    fdd = (fn(best + h) - 2 * c0 + fn(best - h)) / h ** 2
    err = float(np.sqrt(2.0 / fdd)) if fdd > 0 else float("nan")
    return {"delta1e4": float(best), "s": 1.0, "chi2": c0, "at_bound": bool(min(best - DB[0], DB[1] - best) < 0.5),
            "err_delta1e4": err, "err_s": 0.0}


def fit_fixed_multi(os_, ss, fe, fh, t2, poles, de, x, dv, s, var=None):
    L = fh.shape[0]
    tm = np.vstack([HF.morph(fe, fh[l], poles[l], dv[l], s, de) for l in range(L)])
    if var is None:
        v = np.maximum(os_, 1.0)
        for _ in range(2):
            p, mu = HF.solve(os_, ss, tm, v, x)
            k = p[L] + p[L + 1] * x
            v = np.maximum(mu, 1.0) + k * k * ss + (p[:L, None] ** 2 * t2).sum(axis=0)
        var_out = v
    else:
        var_out = var
        p, mu = HF.solve(os_, ss, tm, var, x)
    r = (os_ - mu) / np.sqrt(var_out)
    return {"chi2": float((r * r).sum()), "var": var_out, "p": p, "mu": mu, "tm": tm}


def closure_multi(os_, ss, fe, fh, t2, poles, de, x, start=(0.0, 1.0)):
    """One delta per line (1e-4 units) and a common s (test U3c).  Errors: curvature matrix of chi2 at frozen variance."""
    L = fh.shape[0]
    f0 = fit_fixed_multi(os_, ss, fe, fh, t2, poles, de, x, [0.0] * L, 1.0)
    var = f0["var"]
    best = np.array([start[0]] * L + [start[1]], float)

    def mk(var):
        def fn(v):
            if not (all(DB[0] <= d <= DB[1] for d in v[:L]) and SB[0] <= v[L] <= SB[1]):
                return 1e12
            r = fit_fixed_multi(os_, ss, fe, fh, t2, poles, de, x, [d * 1e-4 for d in v[:L]], v[L], var=var)
            return r["chi2"]
        return fn
    for _ in range(3):
        fn = mk(var)
        cands = []
        for st in (best, best + np.r_[[6.0] * L, 0.0], best - np.r_[[6.0] * L, 0.0], best * np.r_[[1.0] * L, 0.95], best * np.r_[[1.0] * L, 1.05]):
            sim = np.vstack([st] + [st + np.eye(L + 1)[i] * ([2.0] * L + [0.02])[i] for i in range(L + 1)])
            r = minimize(fn, st, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 2000, "initial_simplex": sim})
            cands.append((r.fun, r.x))
        best = min(cands, key=lambda t: t[0])[1]
        var = fit_fixed_multi(os_, ss, fe, fh, t2, poles, de, x, [d * 1e-4 for d in best[:L]], best[L], var=None)["var"]
    fn = mk(var)
    c0 = fn(best)
    hs = np.array([1.0] * L + [0.01])
    Hm = np.zeros((L + 1, L + 1))
    for i in range(L + 1):
        for j in range(i, L + 1):
            ei, ej = np.eye(L + 1)[i] * hs[i], np.eye(L + 1)[j] * hs[j]
            if i == j:
                Hm[i, i] = (fn(best + ei) - 2 * c0 + fn(best - ei)) / hs[i] ** 2
            else:
                Hm[i, j] = Hm[j, i] = (fn(best + ei + ej) - fn(best + ei - ej) - fn(best - ei + ej) + fn(best - ei - ej)) / (4 * hs[i] * hs[j])
    try:
        cov = np.linalg.inv(Hm / 2.0)
        err = np.sqrt(np.where(np.diag(cov) > 0, np.diag(cov), np.nan))
    except np.linalg.LinAlgError:
        err = np.full(L + 1, np.nan)
    atb = bool(any(min(d - DB[0], DB[1] - d) < 0.5 for d in best[:L]) or min(best[L] - SB[0], SB[1] - best[L]) < 0.01)
    return {"deltas1e4": [float(d) for d in best[:L]], "s": float(best[L]), "chi2": float(c0), "err_deltas1e4": [float(e) for e in err[:L]],
            "err_s": float(err[L]), "at_bound": atb}


# ------------------------------------------------------------------ worker
def work(task):
    """task = (mode, name, c, os_, ss, fe, T, T2, poles, de, x [, start]); returns (name, c, result dict)."""
    mode, name, c, os_, ss, fe, T, T2, poles, de, x = task[:11]
    set_fit_mode(mode == "quad")
    L = T.shape[0]
    ndf = int(os_.size - (L + (3 if mode == "quad" else 2)))
    if mode == "sfix":
        f0 = HF.fit_fixed(os_, ss, fe, T, T2, poles, de, x)
        cl = closure_sfix(os_, ss, fe, T, T2, poles, de, x)
        res = {"fixed_chi2": f0["chi2"], "fixed_ndf": ndf, "n_data": float(os_.sum()), **cl, "closure_ndf": ndf - 1}
    elif mode == "multi":
        f0 = fit_fixed_multi(os_, ss, fe, T, T2, poles, de, x, [0.0] * L, 1.0)
        res = {"fixed_chi2": f0["chi2"], "fixed_ndf": ndf, "n_data": float(os_.sum()), **closure_multi(os_, ss, fe, T, T2, poles, de, x), "closure_ndf": ndf - L - 1}
    else:
        f0 = HF.fit_fixed(os_, ss, fe, T, T2, poles, de, x)
        cl = HF.closure(os_, ss, fe, T, T2, poles, de, x)
        res = {"fixed_chi2": f0["chi2"], "fixed_ndf": ndf, "n_data": float(os_.sum()), **cl, "closure_ndf": ndf - 2}
    return name, c, res


def combine_cells(cells, key="delta1e4", ekey="err_delta1e4", idx=None, exclude=()):
    """HF.combine over cells not excluded; idx picks an element of a list-valued key."""
    use = [k for k in cells if k not in exclude]
    g = lambda r, k: (r[k][idx] if idx is not None else r[k])
    return HF.combine([g(cells[k], key) for k in use], [g(cells[k], ekey) for k in use])


def excluded(cells):
    ex = []
    for k, r in cells.items():
        e = r.get("err_delta1e4", r.get("err_deltas1e4"))
        es = r["err_s"]
        bad = r["at_bound"] or not np.isfinite(np.atleast_1d(e)).all() or not np.isfinite(es)
        if bad:
            ex.append(k)
    return sorted(ex, key=int)
