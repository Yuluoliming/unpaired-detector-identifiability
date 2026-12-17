#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HOREV1 - independent second implementation.

Implements SPEC.md of the payload from scratch.  CPU only, no randomness.
Writes horev1_results.json and horev1_curves.npz next to this file.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import math
import sys
import time

import numpy as np
from scipy.optimize import minimize, minimize_scalar

BASE = os.path.dirname(os.path.abspath(__file__))
PAYLOAD = os.path.join(BASE, "payload")
INPUTS = os.path.join(PAYLOAD, "inputs")
OUT_JSON = os.path.join(BASE, "horev1_results.json")
OUT_CURVES = os.path.join(BASE, "horev1_curves.npz")

PTER = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0,
                 50.0, 60.0, 80.0, 100.0, 150.0, 1000.0])

REGIONS = {
    "Jpsi": dict(lo=2.70, hi=3.50, nb=160, nfine=800,
                 lines=["Jpsi"], poles=[3.0969],
                 cells=[2, 3, 7, 8, 12, 13, 17, 18]),
    "psi2S": dict(lo=3.40, hi=4.00, nb=120, nfine=600,
                  lines=["psi2S"], poles=[3.6861],
                  cells=[2, 3, 7, 8, 12, 13, 17, 18]),
    "Ups": dict(lo=8.90, hi=10.90, nb=100, nfine=500,
                lines=["Y1S", "Y2S", "Y3S"],
                poles=[9.4603, 10.02326, 10.3552],
                cells=[2, 3, 7, 8, 12, 13, 17, 18]),
    "Z": dict(lo=60.0, hi=120.0, nb=120, nfine=600,
              lines=["Z"], poles=[91.1876], cells=[4, 8, 9, 13, 14]),
}

# id, region, OS key, SS key, weighted, ref, variants(string), name
CONFIGS = [
    ("A1", "Jpsi", ("ni", "Jpsi_os"), ("ni", "Jpsi_ss_all"), False, None,
     ["V1p", "B", "N", "N15", "N25", "Nfz", "Noff", "Nold", "N_alt", "N_nopass"],
     "Jpsi region, every-pair data, template variants V1p..N_nopass"),
    ("A2", "psi2S", ("ni", "psi2S_os"), ("ni", "psi2S_ss_all"), False, None,
     ["V1p", "B", "N", "N15", "N25", "Nfz", "Noff", "Nold", "N_alt", "N_nopass"],
     "psi(2S) region, every-pair data, template variants V1p..N_nopass"),
    ("A3", "Z", ("gi", "Z_os_all"), ("gi", "Z_ss_all"), False, None,
     ["B", "N", "N15", "N25", "Nfz", "Noff", "Nold"],
     "Z region, every-pair data, seven variants"),
    ("A4", "Ups", ("gi", "Ups_os_all"), ("gi", "Ups_ss_all"), True, "N",
     ["B", "N", "N15", "N25", "Nfz", "Noff", "Nold"],
     "Upsilon region, pair-pT weighted on N, every-pair data"),
    ("B1", "Z", ("gi", "Z_os_all"), ("gi", "Z_ss_all"), False, None,
     ["N", "V1"], "Z region, every-pair data, N and V1"),
    ("B2", "Ups", ("gi", "Ups_os_all"), ("gi", "Ups_ss_all"), True, "N",
     ["N"], "Upsilon region, weighted on N, every-pair data, variant N"),
    ("B3", "Ups", ("gi", "Ups_os_all"), ("gi", "Ups_ss_all"), True, "V1",
     ["V1"], "Upsilon region, weighted on V1, every-pair data, variant V1"),
    ("B4", "Z", ("gi", "Z_os_glob"), ("gi", "Z_ss_glob"), False, None,
     ["N", "V1"], "Z region, global-track data, N and V1"),
    ("B5", "Ups", ("gi", "Ups_os_glob"), ("gi", "Ups_ss_glob"), True, "N",
     ["N"], "Upsilon region, weighted on N, global-track data, variant N"),
    ("B6", "Ups", ("gi", "Ups_os_glob"), ("gi", "Ups_ss_glob"), True, "V1",
     ["V1"], "Upsilon region, weighted on V1, global-track data, variant V1"),
    ("B7", "Z", ("gi", "Z_os_glob"), ("gi", "Z_ss_all"), False, None,
     ["N", "V1"], "Z region, global-track OS with every-pair SS, N and V1"),
    ("B8", "Ups", ("gi", "Ups_os_glob"), ("gi", "Ups_ss_all"), True, "N",
     ["N"], "Upsilon region, weighted on N, global OS / every-pair SS, variant N"),
    ("B9", "Ups", ("gi", "Ups_os_glob"), ("gi", "Ups_ss_all"), True, "V1",
     ["V1"], "Upsilon region, weighted on V1, global OS / every-pair SS, variant V1"),
]
CFG_BY_ID = {c[0]: c for c in CONFIGS}

DB = (-50.0, 50.0)   # delta1e4
SB = (0.6, 1.6)      # s

DATA = {}
TPL = {}


def load_all():
    if DATA:
        return
    for tag, fn in (("ni", "ni_data.npz"), ("gi", "gi_data.npz")):
        z = np.load(os.path.join(INPUTS, fn))
        DATA[tag] = {k: z[k] for k in z.files}
    for line in ("Jpsi", "psi2S", "Y1S", "Y2S", "Y3S", "Z"):
        z = np.load(os.path.join(INPUTS, "templates_%s.npz" % line))
        TPL[line] = {k: z[k] for k in z.files}


def region_grid(reg):
    r = REGIONS[reg]
    lo, hi, nb = r["lo"], r["hi"], r["nb"]
    de = np.linspace(lo, hi, nb + 1)
    fe = np.linspace(lo, hi, 5 * nb + 1)
    c = 0.5 * (de[:-1] + de[1:])
    x = (c - 0.5 * (lo + hi)) / (0.5 * (hi - lo))
    return de, fe, c, x


def rebin(mat):
    """Sum consecutive groups of 5 fine bins along the last axis."""
    shp = mat.shape
    return mat.reshape(shp[:-1] + (shp[-1] // 5, 5)).sum(axis=-1)


def raw_templates(reg, cell, variant):
    """h2, w2 of one (cell, variant): shape (L, 14, nfine) each."""
    lines = REGIONS[reg]["lines"]
    h2 = np.empty((len(lines), 14, REGIONS[reg]["nfine"]))
    w2 = np.empty_like(h2)
    for i, line in enumerate(lines):
        t = TPL[line]
        pos = list(np.asarray(t["cells"]).tolist()).index(int(cell))
        a = np.asarray(t[variant], dtype=np.float64)
        h2[i] = a[0][pos]
        w2[i] = a[1][pos]
    return h2, w2


def build_T(h2, w2, fw=None):
    """SPEC 5.2 (+5.3 weights).  Returns T (L,nfine) unit area, T2 (L,nb)."""
    if fw is None:
        hh, ww = h2, w2
    else:
        hh = h2 * fw[:, :, None]
        ww = w2 * fw[:, :, None] ** 2
    fh = hh.sum(axis=1)
    f2 = ww.sum(axis=1)
    tot = fh.sum(axis=1)
    if np.any(tot <= 0.0):
        raise ZeroDivisionError("template line with zero total")
    T = fh / tot[:, None]
    T2 = rebin(f2) / tot[:, None] ** 2
    return T, T2, fh, tot


def morph(T, poles, d, s, fe, de):
    """SPEC 5.4, long-column operations (no per-bin Python loop)."""
    L = T.shape[0]
    out = np.empty((L, de.size - 1))
    cum = np.empty((L, fe.size))
    cum[:, 0] = 0.0
    np.cumsum(T, axis=1, out=cum[:, 1:])
    for l in range(L):
        e = (1.0 + d) * (poles[l] + s * (fe - poles[l]))
        out[l] = np.diff(np.interp(de, e, cum[l]))
    return out


def solve_box(cols, OS, SS, var, x):
    """SPEC 5.5: linear least squares of (N_l, k0, k1)."""
    sw = 1.0 / np.sqrt(var)
    A = (cols * sw[None, :]).T
    y = OS * sw
    sc = np.sqrt((A * A).sum(axis=0))
    sc[sc == 0.0] = 1.0
    p = np.linalg.lstsq(A / sc, y, rcond=None)[0] / sc
    mu = cols.T @ p
    return p, mu


def make_cols(tm, SS, x):
    return np.vstack([tm, SS[None, :], (SS * x)[None, :]])


def fit_fixed(OS, SS, T, T2, poles, de, fe, x, d=0.0, s=1.0, var=None):
    """SPEC 5.6."""
    L = T.shape[0]
    tm = morph(T, poles, d, s, fe, de)
    cols = make_cols(tm, SS, x)
    if var is not None:
        p, mu = solve_box(cols, OS, SS, np.asarray(var, dtype=np.float64), x)
        var_out = np.asarray(var, dtype=np.float64)
        vsolve = var_out
    else:
        v = np.maximum(OS, 1.0)
        vsolve = v
        for _ in range(2):
            vsolve = v
            p, mu = solve_box(cols, OS, SS, v, x)
            k = p[L] + p[L + 1] * x
            v = np.maximum(mu, 1.0) + k * k * SS \
                + np.einsum("l,lb->b", p[:L] ** 2, T2)
        var_out = v
    r = (OS - mu) / np.sqrt(var_out)
    chi2 = float(np.sum(r * r))
    bkg = (p[L] + p[L + 1] * x) * SS
    lines = p[:L, None] * tm
    return dict(p=p, mu=mu, var=var_out, chi2=chi2, bkg=bkg, lines=lines,
                tm=tm, cols=cols, vsolve=vsolve)


def sigma68(fe, fh):
    c = np.cumsum(fh) / fh.sum()
    q84 = np.interp(0.84, c, fe[1:])
    q16 = np.interp(0.16, c, fe[1:])
    return 0.5 * (q84 - q16)


def upsilon_weights(reg, cell, variant, os3, ss3, c):
    """SPEC 5.3.  Returns fw (L,14) and the diagnostics of the last iteration."""
    r = REGIONS[reg]
    L = len(r["lines"])
    h2, w2 = raw_templates(reg, cell, variant)
    fw = np.ones((L, 14))
    fe = np.linspace(r["lo"], r["hi"], 5 * r["nb"] + 1)
    de, _, cgrid, x = region_grid(reg)
    OS = os3.sum(axis=0)
    SS = ss3.sum(axis=0)
    SS2 = ss3
    diag = None
    for it in (1, 2):
        fh = np.stack([(h2[l] * fw[l][:, None]).sum(axis=0) for l in range(L)])
        tot = fh.sum(axis=1)
        if np.any(tot <= 0.0):
            break
        fhn = fh / tot[:, None]
        f = fit_fixed(OS, SS, fhn, np.zeros((L, r["nb"])), r["poles"],
                      de, fe, x, 0.0, 1.0)
        p = f["p"]
        kk = p[L] + p[L + 1] * x
        diag = []
        for li in range(L):
            sg = sigma68(fe, fhn[li])
            inw = np.abs(cgrid - r["poles"][li]) < 2.0 * sg
            if inw.sum() < 2:
                diag.append(None)
                continue
            Bw = np.sum((kk * SS)[inw])
            ssw = SS2[:, inw].sum(axis=1)
            bkg = Bw * ssw / max(ssw.sum(), 1e-9)
            leak = np.zeros(14)
            for lj in range(L):
                if lj == li:
                    continue
                hh = h2[lj] * fw[lj][:, None]
                leak += p[lj] * rebin(hh)[:, inw].sum(axis=1) / hh.sum()
            sig = np.clip(os3[:, inw].sum(axis=1) - bkg - leak, 0.0, None)
            mod = rebin(h2[li])[:, inw].sum(axis=1)
            if sig.sum() <= 0.0 or mod.sum() <= 0.0:
                diag.append(None)
                continue
            newfw = np.zeros(14)
            mpos = mod > 0.0
            newfw[mpos] = (sig[mpos] / sig.sum()) / (mod[mpos] / mod.sum())
            fw[li] = newfw
            diag.append(dict(sig=sig, mod=mod, inw=inw))
    return fw, diag


def combine(values, errors):
    v = np.asarray(values, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    ok = np.isfinite(e) & (e > 0.0)
    if not np.any(ok):
        return dict(mean=float("nan"), err=float("nan"),
                    chi2=float("nan"), ndf=-1)
    w = 1.0 / e[ok] ** 2
    mean = float(np.sum(w * v[ok]) / np.sum(w))
    err = float(1.0 / math.sqrt(np.sum(w)))
    chi2 = float(np.sum(w * (v[ok] - mean) ** 2))
    return dict(mean=mean, err=err, chi2=chi2, ndf=int(ok.sum()) - 1)


def closure_fit(OS, SS, T, T2, poles, de, fe, x):
    """SPEC 5.7 + 5.8."""
    L = T.shape[0]
    nb = OS.size
    f0 = fit_fixed(OS, SS, T, T2, poles, de, fe, x, 0.0, 1.0)
    var = f0["var"]

    def make_fn(vv):
        def fn(v):
            d1 = float(v[0])
            ss = float(v[1])
            if not np.isfinite(d1) or not np.isfinite(ss):
                return 1e12
            if d1 < DB[0] or d1 > DB[1] or ss < SB[0] or ss > SB[1]:
                return 1e12
            tm = morph(T, poles, d1 * 1e-4, ss, fe, de)
            cols = make_cols(tm, SS, x)
            p, mu = solve_box(cols, OS, SS, vv, x)
            return float(np.sum((OS - mu) ** 2 / vv))

        return fn

    best = np.array([0.0, 1.0])
    for _rnd in (1, 2, 3):
        fn = make_fn(var)
        starts = [best.copy(),
                  best + np.array([8.0, 0.0]),
                  best + np.array([-8.0, 0.0]),
                  np.array([best[0], 0.92 * best[1]]),
                  np.array([best[0], 1.08 * best[1]])]
        cand = []
        for st in starts:
            simp = np.array([st,
                             st + np.array([2.0, 0.0]),
                             st + np.array([0.0, 0.02])])
            res = minimize(fn, st, method="Nelder-Mead",
                           options=dict(xatol=1e-4, fatol=1e-5, maxiter=500,
                                        initial_simplex=simp))
            cand.append((float(res.fun), np.array(res.x, dtype=np.float64)))
        funs = [cc[0] for cc in cand]
        best = cand[int(np.argmin(funs))][1]
        f = fit_fixed(OS, SS, T, T2, poles, de, fe, x,
                      best[0] * 1e-4, best[1])
        var = f["var"]

    fn = make_fn(var)
    chi2 = fn(best)
    d1 = float(best[0])
    sv = float(best[1])
    at_bound = bool(min(d1 - DB[0], DB[1] - d1) < 0.5
                    or min(sv - SB[0], SB[1] - sv) < 0.01)

    out = dict(delta1e4=d1, s=sv, chi2=chi2, at_bound=at_bound,
               hess_err=None,
               err_delta1e4=float("nan"), err_s=float("nan"),
               err_delta_cross=float("nan"), err_s_cross=float("nan"))
    if not at_bound:
        c0 = chi2
        hd, hs = 1.0, 0.01
        fdd = (fn(best + np.array([hd, 0.0])) - 2.0 * c0
               + fn(best - np.array([hd, 0.0]))) / hd ** 2
        fss = (fn(best + np.array([0.0, hs])) - 2.0 * c0
               + fn(best - np.array([0.0, hs]))) / hs ** 2
        fds = (fn(best + np.array([hd, hs])) - fn(best + np.array([hd, -hs]))
               - fn(best + np.array([-hd, hs])) + fn(best - np.array([hd, hs]))) \
            / (4.0 * hd * hs)
        Hm = np.array([[fdd, fds], [fds, fss]]) / 2.0
        cov = None
        try:
            cov = np.linalg.inv(Hm)
        except np.linalg.LinAlgError:
            cov = None
        if cov is None or not np.all(np.isfinite(cov)):
            sd0, ss0 = 3.0, 0.03
        else:
            sd0 = math.sqrt(abs(cov[0, 0]))
            ss0 = math.sqrt(abs(cov[1, 1]))
            if not np.isfinite(sd0):
                sd0 = 3.0
            if not np.isfinite(ss0):
                ss0 = 0.03
        sd0 = min(sd0, 15.0)
        ss0 = min(ss0, 0.15)
        out["hess_err"] = [float(sd0), float(ss0)]

        def prof(which, centre, scale):
            lo_, hi_ = DB if which == 0 else SB
            grid = np.clip(centre + scale * np.linspace(-4.0, 4.0, 25),
                           lo_, hi_)
            vals = np.empty(25)
            for i in range(25):
                g = float(grid[i])
                if which == 0:
                    r = minimize_scalar(
                        lambda s_: fn(np.array([g, s_])), method="bounded",
                        bounds=SB, options=dict(xatol=1e-5))
                else:
                    r = minimize_scalar(
                        lambda d_: fn(np.array([d_, g])), method="bounded",
                        bounds=DB, options=dict(xatol=1e-4))
                vals[i] = float(r.fun)
            vals = vals - min(c0, float(vals.min()))
            sel = vals < 6.0
            err = float("nan")
            if int(sel.sum()) >= 3:
                a = np.polyfit(grid[sel] - centre, vals[sel], 2)
                if a[0] > 0:
                    err = float(1.0 / math.sqrt(a[0]))
            lo = float("nan")
            hi = float("nan")
            if vals[0] > 1.0:
                lo = float(np.interp(1.0, vals[:13][::-1], grid[:13][::-1]))
            if vals[-1] > 1.0:
                hi = float(np.interp(1.0, vals[12:], grid[12:]))
            cross = 0.5 * (hi - lo)
            return err, cross

        ed, cd = prof(0, d1, sd0)
        es, cs = prof(1, sv, ss0)
        out["err_delta1e4"] = ed
        out["err_s"] = es
        out["err_delta_cross"] = cd
        out["err_s_cross"] = cs
    else:
        pass

    tm = morph(T, poles, d1 * 1e-4, sv, fe, de)
    p, _mu = solve_box(make_cols(tm, SS, x), OS, SS, var, x)
    return out, p, f0


def run_one(args):
    cfg_id, variant, cell = args
    _cid, reg, oskey, sskey, weighted, ref, variants, _name = CFG_BY_ID[cfg_id]
    r = REGIONS[reg]
    de, fe, cgrid, x = region_grid(reg)
    os3 = np.asarray(DATA[oskey[0]][oskey[1]][cell], dtype=np.float64)
    ss3 = np.asarray(DATA[sskey[0]][sskey[1]][cell], dtype=np.float64)
    OS = os3.sum(axis=0)
    SS = ss3.sum(axis=0)
    L = len(r["lines"])

    fw = None
    if weighted:
        fw, _diag = upsilon_weights(reg, cell, ref, os3, ss3, cgrid)
    h2, w2 = raw_templates(reg, cell, variant)
    T, T2, _fh, _tot = build_T(h2, w2, fw)
    if not np.all(np.isfinite(T)) or not np.all(np.isfinite(T2)):
        raise FloatingPointError("non-finite template")

    f0 = fit_fixed(OS, SS, T, T2, r["poles"], de, fe, x, 0.0, 1.0)
    clos, pc, _ = closure_fit(OS, SS, T, T2, r["poles"], de, fe, x)

    res = dict(
        n_data=float(OS.sum()),
        fixed_chi2=f0["chi2"],
        fixed_ndf=int(r["nb"] - (L + 2)),
        fixed_yields=[float(v) for v in f0["p"][:L]],
        fixed_k0=float(f0["p"][L]),
        fixed_k1=float(f0["p"][L + 1]),
        delta1e4=clos["delta1e4"],
        s=clos["s"],
        chi2=clos["chi2"],
        closure_ndf=int(r["nb"] - (L + 2) - 2),
        at_bound=bool(clos["at_bound"]),
        err_delta1e4=clos["err_delta1e4"],
        err_s=clos["err_s"],
        err_delta_cross=clos["err_delta_cross"],
        err_s_cross=clos["err_s_cross"],
        hess_err=clos["hess_err"],
        closure_yields=[float(v) for v in pc[:L]],
        closure_k0=float(pc[L]),
        closure_k1=float(pc[L + 1]),
    )
    curves = {
        "%s|%s|%d|mu" % (cfg_id, variant, cell): np.asarray(f0["mu"]),
        "%s|%s|%d|bkg" % (cfg_id, variant, cell): np.asarray(f0["bkg"]),
        "%s|%s|%d|var" % (cfg_id, variant, cell): np.asarray(f0["var"]),
        "%s|%s|%d|lines" % (cfg_id, variant, cell): np.asarray(f0["lines"]),
    }
    meta = dict(fw=None if fw is None else fw)
    return (cfg_id, variant, cell), res, curves, meta


def _init():
    load_all()


def sanitize(o):
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def load_existing():
    res = {}
    curves = {}
    if os.path.isfile(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as fh:
            res = json.load(fh)
    if os.path.isfile(OUT_CURVES):
        z = np.load(OUT_CURVES)
        curves = {k: z[k] for k in z.files}
    return res, curves


def main(argv):
    ids = None
    procs = 4
    for a in argv[1:]:
        if a.startswith("--configs="):
            ids = [s for s in a.split("=", 1)[1].split(",") if s]
        elif a.startswith("--procs="):
            procs = int(a.split("=", 1)[1])
    if ids is None:
        ids = [c[0] for c in CONFIGS]
    want = set(ids)

    t0 = time.time()
    load_all()

    results, curves = load_existing()
    cfg_out = results.get("configurations", {})
    tasks = []
    for cid, reg, oskey, sskey, weighted, ref, variants, _n in CONFIGS:
        if cid not in want:
            continue
        for v in variants:
            for cell in REGIONS[reg]["cells"]:
                tasks.append((cid, v, cell))
    print("tasks:", len(tasks), flush=True)

    gathered = {}
    if procs > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=procs, initializer=_init) as pool:
            for key, res, cv, meta in pool.imap_unordered(run_one, tasks,
                                                          chunksize=1):
                gathered[key] = (res, cv, meta)
    else:
        for t in tasks:
            key, res, cv, meta = run_one(t)
            gathered[key] = (res, cv, meta)

    # assemble per configuration
    for cid, reg, oskey, sskey, weighted, ref, variants, name in CONFIGS:
        if cid not in want:
            continue
        r = REGIONS[reg]
        cells = list(r["cells"])
        L = len(r["lines"])
        # exclusion over all listed variants
        excluded = set()
        for v in variants:
            for cell in cells:
                res = gathered[(cid, v, cell)][0]
                if res["at_bound"] or not (res["err_delta1e4"] is not None
                                           and math.isfinite(res["err_delta1e4"])) \
                        or not (res["err_s"] is not None
                                and math.isfinite(res["err_s"])):
                    excluded.add(cell)
        excluded_sorted = sorted(excluded)
        use = [ce for ce in cells if ce not in excluded]

        pt_weights = None
        if weighted:
            pt_weights = {}
            for cell in cells:
                m = gathered[(cid, variants[0], cell)][2]["fw"]
                pt_weights[str(cell)] = {r["lines"][l]: [float(z) for z in m[l]]
                                         for l in range(L)}
                for v in variants[1:]:
                    m2 = gathered[(cid, v, cell)][2]["fw"]
                    if not np.array_equal(m, m2):
                        print("WARN: fw differs between variants",
                              cid, cell, v, flush=True)

        vout = {}
        for v in variants:
            cellmap = {}
            for cell in cells:
                res, cv, _meta = gathered[(cid, v, cell)]
                cellmap[str(cell)] = res
                curves.update(cv)

            # OS / SS curves (once per configuration)
            if v == variants[0]:
                for cell in cells:
                    os3 = np.asarray(DATA[oskey[0]][oskey[1]][cell],
                                     dtype=np.float64)
                    ss3 = np.asarray(DATA[sskey[0]][sskey[1]][cell],
                                     dtype=np.float64)
                    curves["%s|os|%d" % (cid, cell)] = os3.sum(axis=0)
                    curves["%s|ss|%d" % (cid, cell)] = ss3.sum(axis=0)

            sum_fixed_chi2 = float(sum(cellmap[str(ce)]["fixed_chi2"]
                                       for ce in cells))
            sum_fixed_ndf = int(sum(cellmap[str(ce)]["fixed_ndf"]
                                    for ce in cells))
            sum_fixed_chi2_used = float(sum(cellmap[str(ce)]["fixed_chi2"]
                                            for ce in use)) if use else 0.0
            sum_fixed_ndf_used = int(sum(cellmap[str(ce)]["fixed_ndf"]
                                         for ce in use)) if use else 0
            cd = combine([cellmap[str(ce)]["delta1e4"] for ce in use],
                         [cellmap[str(ce)]["err_delta1e4"] for ce in use])
            cs = combine([cellmap[str(ce)]["s"] for ce in use],
                         [cellmap[str(ce)]["err_s"] for ce in use])
            vout[v] = dict(
                cells=cellmap,
                sum_fixed_chi2=sum_fixed_chi2,
                sum_fixed_ndf=sum_fixed_ndf,
                sum_fixed_chi2_cells_used=sum_fixed_chi2_used,
                sum_fixed_ndf_cells_used=sum_fixed_ndf_used,
                combined_delta1e4=cd,
                combined_s=cs,
            )

        cfg_out[cid] = dict(
            name=name, region=reg, lines=list(r["lines"]), cells=cells,
            weight_pt=bool(weighted), weight_reference=ref,
            variants_order=list(variants),
            excluded_cells=[str(z) for z in excluded_sorted],
            pt_weights=pt_weights,
            variants=vout,
        )

    results["task"] = "HOREV1"
    results["implementation"] = (
        "Python %d.%d.%d; numpy %s; scipy %s; CPU only, no random numbers"
        % (sys.version_info[0], sys.version_info[1], sys.version_info[2],
           np.__version__, __import__("scipy").__version__))
    results["configurations"] = cfg_out
    results["wall_s"] = float(time.time() - t0)

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(sanitize(results), fh, indent=1, sort_keys=False)
    np.savez_compressed(OUT_CURVES, **{k: v for k, v in curves.items()
                                       if v is not None})
    print("wall_s", results["wall_s"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
