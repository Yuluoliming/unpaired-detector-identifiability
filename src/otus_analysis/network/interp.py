# -*- coding: utf-8 -*-
"""otus_analysis.network.interp -- the fits of the held-out interpolation (J/psi, psi(2S), Upsilon, Z spectra).

Per cell, the opposite-sign spectrum is fitted as  OS = sum_l N_l T_l + (k0 + k1 x) SS  (x the bin centre scaled
to [-1, 1]; SS the same-sign template), with the variance model of two passes
    var = max(mu, 1) + k^2 SS + sum_l N_l^2 T2_l.
The closure fit lets every line's template move: its fine histogram is stretched about the pole by s and scaled by
1 + delta (morph); delta (in 1e-4) and s are bounded by DB and SB, the minimum is found by Nelder-Mead from five
starts (three rounds, the variance re-frozen at the best model), and the errors come from profiles.
`combine` is the inverse-variance mean over cells.

Replaces: probes/2026-12-03_heldout_interpolation/ho_fit.py (rebin, morph, solve, fit_fixed, chi2_at, closure,
sigma68, combine, DB, SB, REGION_LINES, GROUPS) and ho_common.py (REGIONS, ONIA_CELLS, Z_CELLS, PTE, NPT, POLES, WINS,
edges); probes/2026-12-04_network_interpolation/ni_fit.py (build with the arrays given, work, and the combination
over cells of its main); pool_mass of ho_model.py and ni_truth.py.  ni_fit.py reused ho_fit unchanged.
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .grid import M_MU

REGIONS = {
    "Jpsi": (2.70, 3.50, 0.005, 5, "onia"),
    "psi2S": (3.40, 4.00, 0.005, 5, "onia"),
    "Ups": (8.90, 10.90, 0.020, 5, "onia"),
    "Z": (60.0, 120.0, 0.5, 5, "Z"),
}                                   # (low edge, high edge, bin width, fine bins per bin, cell grid) [GeV]
ONIA_CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
Z_CELLS = (4, 8, 9, 13, 14)
PTE = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 150, 1000.0])
NPT = PTE.size - 1
POLES = {"Jpsi": 3.0969, "psi2S": 3.6861, "Y1S": 9.4603, "Y2S": 10.02326, "Y3S": 10.3552, "Z": 91.1876}
WINS = {"Jpsi": (2.95, 3.25)}       # hard window used by the data-count check
REGION_LINES = {"Jpsi": ["Jpsi"], "psi2S": ["psi2S"], "Ups": ["Y1S", "Y2S", "Y3S"], "Z": ["Z"]}
GROUPS = {"Jpsi": ((2, 3, 7, 8), (12, 13, 17, 18)), "psi2S": ((2, 3, 7, 8), (12, 13, 17, 18)),
          "Ups": ((2, 3, 7, 8), (12, 13, 17, 18)), "Z": ((4, 8, 9), (13, 14))}
DB, SB = (-50.0, 50.0), (0.6, 1.6)  # bounds on delta (1e-4) and s; a cell at a bound is excluded from the combination


def edges(reg, fine=False):
    """Mass bin edges of a region (fine: the model's histogram bins)."""
    lo, hi, w, f, _ = REGIONS[reg]
    n = int(round((hi - lo) / w))
    return np.linspace(lo, hi, n * (f if fine else 1) + 1)


def rebin(a, k=5):
    return a.reshape(a.shape[:-1] + (-1, k)).sum(axis=-1)


def morph(fe, fh, pole, d, s, de):
    """Fine histogram fh on edges fe stretched about pole by s and scaled by 1+d, rebinned to data edges de."""
    e = (1.0 + d) * (pole + s * (fe - pole))
    cum = np.concatenate([[0.0], np.cumsum(fh)])
    return np.diff(np.interp(de, e, cum))


def solve(os_, ss, tm, var, x):
    """Weighted linear solve for N_l, k0, k1.  tm: (L, nb) unit-area templates."""
    cols = np.vstack([tm, ss[None, :], (ss * x)[None, :]])
    sw = 1.0 / np.sqrt(var)
    A = (cols * sw).T
    y = os_ * sw
    sc = np.sqrt((A * A).sum(axis=0))
    sc[sc == 0] = 1.0
    p = np.linalg.lstsq(A / sc, y, rcond=None)[0] / sc
    mu = cols.T @ p
    return p, mu


def fit_fixed(os_, ss, fe, fh, t2, poles, de, x, d=0.0, s=1.0, var=None):
    """Two-pass fixed variance model.  fh (L, nfine) unit-area; t2 (L, nb) template variance per unit N^2.  Returns dict."""
    L = fh.shape[0]
    tm = np.vstack([morph(fe, fh[l], poles[l], d, s, de) for l in range(L)])
    if var is None:
        v = np.maximum(os_, 1.0)
        for _ in range(2):
            p, mu = solve(os_, ss, tm, v, x)
            k = p[L] + p[L + 1] * x
            v = np.maximum(mu, 1.0) + k * k * ss + (p[:L, None] ** 2 * t2).sum(axis=0)
        var_out = v
    else:
        var_out = var
        p, mu = solve(os_, ss, tm, var, x)
    r = (os_ - mu) / np.sqrt(var_out)
    k = p[L] + p[L + 1] * x
    return {"chi2": float((r * r).sum()), "p": p, "mu": mu, "var": var_out, "bkg": k * ss, "tm": tm}


def chi2_at(os_, ss, fe, fh, poles, de, x, d, s, var):
    L = fh.shape[0]
    tm = np.vstack([morph(fe, fh[l], poles[l], d, s, de) for l in range(L)])
    p, mu = solve(os_, ss, tm, var, x)
    return float((((os_ - mu) ** 2) / var).sum())


def _profile(fn, which, centre, scale, c0, bounds_delta, bounds_s):
    """Profile error of delta (which 0) or s (which 1): (quadratic fit to the profile below 6, half the width at +1)."""
    lo_, hi_ = (bounds_delta if which == 0 else bounds_s)
    grid = np.clip(centre + scale * np.linspace(-4, 4, 25), lo_, hi_)
    vals = []
    for g in grid:
        if which == 0:
            inner = minimize_scalar(lambda t: fn(np.array([g, t])), bounds=bounds_s, method="bounded", options={"xatol": 1e-5})
        else:
            inner = minimize_scalar(lambda t: fn(np.array([t, g])), bounds=bounds_delta, method="bounded", options={"xatol": 1e-4})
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


def closure(os_, ss, fe, fh, t2, poles, de, x, bounds_delta=DB, bounds_s=SB):
    """Best (delta, s) within the bounds and profile errors (ho_fit.closure; the bounds were its module globals)."""
    f0 = fit_fixed(os_, ss, fe, fh, t2, poles, de, x)
    var = f0["var"]

    def mk(var):
        def fn(v):
            if not (bounds_delta[0] <= v[0] <= bounds_delta[1] and bounds_s[0] <= v[1] <= bounds_s[1]):
                return 1e12
            return chi2_at(os_, ss, fe, fh, poles, de, x, v[0] * 1e-4, v[1], var)
        return fn
    best = np.array([0.0, 1.0])
    for it in range(3):
        fn = mk(var)
        cands = []
        for st in ([best[0], best[1]], [best[0] + 8, best[1]], [best[0] - 8, best[1]], [best[0], best[1] * 0.92], [best[0], best[1] * 1.08]):
            st = np.array(st)
            r = minimize(fn, st, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 500,
                                                               "initial_simplex": np.array([st, st + [2.0, 0.0], st + [0.0, 0.02]])})
            cands.append((r.fun, r.x))
        best = min(cands, key=lambda t: t[0])[1]
        fb = fit_fixed(os_, ss, fe, fh, t2, poles, de, x, best[0] * 1e-4, best[1], var=None)  # re-freeze the variance at the best model
        var = fb["var"]
    fn = mk(var)
    c0 = fn(best)
    out = {"delta1e4": float(best[0]), "s": float(best[1]), "chi2": c0,
           "at_bound": bool(min(best[0] - bounds_delta[0], bounds_delta[1] - best[0]) < 0.5
                            or min(best[1] - bounds_s[0], bounds_s[1] - best[1]) < 0.01)}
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
    out["err_delta1e4"], out["err_delta_cross"] = _profile(fn, 0, best[0], sd0, c0, bounds_delta, bounds_s)
    out["err_s"], out["err_s_cross"] = _profile(fn, 1, best[1], ss0, c0, bounds_delta, bounds_s)
    out["hess_err"] = [float(sd0), float(ss0)]
    return out


def sigma68(fe, fh):
    """Half of the central 68% (16% to 84%) of a fine histogram."""
    c = np.cumsum(fh) / fh.sum()
    return 0.5 * (np.interp(0.84, c, fe[1:]) - np.interp(0.16, c, fe[1:]))


def combine(vals, errs):
    """Inverse-variance mean of the values with finite positive errors, its error, chi2 and ndf."""
    v, e = np.array(vals, float), np.array(errs, float)
    ok = np.isfinite(e) & (e > 0)
    w = 1.0 / e[ok] ** 2
    m = float((w * v[ok]).sum() / w.sum())
    return {"mean": m, "err": float(1.0 / np.sqrt(w.sum())), "chi2": float((w * (v[ok] - m) ** 2).sum()), "ndf": int(ok.sum() - 1)}


def _pt_weights(lines, h2, fw, os3, ss3, os_, ss, fe, de, x, centres, poles, nb):
    """Two rounds of the Upsilon pT weights of each line (ni_fit.build with weight_pt; h2 the reference variant)."""
    info = {}
    for _ in range(2):
        fh = np.vstack([(h2[l] * fw[l][:, None]).sum(axis=0) for l in lines])
        tot = fh.sum(axis=1)
        if (tot <= 0).any():
            break
        fhn = fh / tot[:, None]
        f1 = fit_fixed(os_, ss, fe, fhn, np.zeros((len(lines), nb)), poles, de, x)
        p, L = f1["p"], len(lines)
        kk = p[L] + p[L + 1] * x
        for li, l in enumerate(lines):
            sg = sigma68(fe, fhn[li])
            inw = np.abs(centres - poles[li]) < 2.0 * sg
            if inw.sum() < 2:
                continue
            Bw = float((kk * ss)[inw].sum())
            ssw = ss3[:, inw].sum(axis=1)
            bkg = Bw * ssw / max(ssw.sum(), 1e-9)
            leak = np.zeros(NPT)
            for lj, l2 in enumerate(lines):
                if lj == li:
                    continue
                hh = h2[l2] * fw[l2][:, None]
                leak += p[lj] * rebin(hh)[:, inw].sum(axis=1) / hh.sum()
            sig = np.clip(os3[:, inw].sum(axis=1) - bkg - leak, 0.0, None)
            mod = rebin(h2[l])[:, inw].sum(axis=1)
            if sig.sum() <= 0 or mod.sum() <= 0:
                continue
            fw[l] = np.where(mod > 0, (sig / sig.sum()) / np.where(mod > 0, mod / mod.sum(), 1.0), 0.0)
            info["sigma68_" + l] = float(sg)
    return fw, info


def build_templates(region, variants, models, osd, ssd, weight_pt=False, ref=None):
    """Per cell of a region: the data (os, ss summed over pT), the unit-area templates T (L, nfine) and their variance
    T2 (L, nb) of each variant (ni_fit.build).  models: {line: {"cells": [cell], "h": {variant: (2, ncell, NPT, nfine)}}}
    (histograms and sums of squared weights); osd, ssd: (cell, NPT, nb) arrays of the data."""
    lines = REGION_LINES[region]
    ed, fe = edges(region), edges(region, fine=True)
    nb = ed.size - 1
    x = (0.5 * (ed[1:] + ed[:-1]) - 0.5 * (ed[0] + ed[-1])) / (0.5 * (ed[-1] - ed[0]))
    cells_use = ONIA_CELLS if REGIONS[region][4] == "onia" else Z_CELLS
    centres = 0.5 * (ed[1:] + ed[:-1])
    out = {"cells": {}, "de": ed, "x": x, "centres": centres, "fe": fe, "lines": lines}
    for c in cells_use:
        ic = {l: models[l]["cells"].index(c) for l in lines}
        os3, ss3 = osd[c], ssd[c]
        os_, ss = os3.sum(axis=0), ss3.sum(axis=0)
        need = list(variants) + ([ref] if (weight_pt and ref not in variants) else [])
        h2 = {v: {l: models[l]["h"][v][0][ic[l]] for l in lines} for v in need}
        w2 = {v: {l: models[l]["h"][v][1][ic[l]] for l in lines} for v in need}
        poles = [POLES[l] for l in lines]
        fw = {l: np.ones(NPT) for l in lines}
        info = {}
        if weight_pt:
            fw, info = _pt_weights(lines, h2[ref], fw, os3, ss3, os_, ss, fe, ed, x, centres, poles, nb)
        T, T2 = {}, {}
        for v in variants:
            fh = np.vstack([(h2[v][l] * fw[l][:, None]).sum(axis=0) for l in lines])
            f2 = np.vstack([(w2[v][l] * (fw[l] ** 2)[:, None]).sum(axis=0) for l in lines])
            tot = fh.sum(axis=1)
            T[v] = fh / tot[:, None]
            T2[v] = rebin(f2) / (tot[:, None] ** 2)
        out["cells"][c] = {"os": os_, "ss": ss, "T": T, "T2": T2, "poles": poles, "fw": {l: fw[l].tolist() for l in lines}, "info": info}
    return out


def fit_cell(os_, ss, fe, T, T2, poles, de, x, bounds_delta=DB, bounds_s=SB):
    """The fixed fit and the closure fit of one cell for every variant of T (ni_fit.work).
    -> {variant: (record, curves)}."""
    out = {}
    for v in T:
        f0 = fit_fixed(os_, ss, fe, T[v], T2[v], poles, de, x)
        cl = closure(os_, ss, fe, T[v], T2[v], poles, de, x, bounds_delta, bounds_s)
        ndf = int(os_.size - (T[v].shape[0] + 2))
        out[v] = ({"fixed_chi2": f0["chi2"], "fixed_ndf": ndf, "n_data": float(os_.sum()), **cl, "closure_ndf": ndf - 2},
                  {"mu": f0["mu"], "bkg": f0["bkg"], "var": f0["var"], "lines": np.array([f0["p"][li] * f0["tm"][li] for li in range(T[v].shape[0])])})
    return out


def excluded_cells(records):
    """Cells excluded from the combination: at a bound or with a non-finite error in ANY variant (ni_fit.main).
    records: {variant: {cell (str): record}}."""
    return sorted({c for rv in records.values() for c, r in rv.items()
                   if r["at_bound"] or not np.isfinite(r["err_delta1e4"]) or not np.isfinite(r["err_s"])}, key=int)


def combine_cells(cells, excl):
    """Sums over the cells and the combination over the cells not excluded (ni_fit.main).  cells: {cell (str): record}."""
    use = [k for k in cells if k not in excl]
    return {"sum_fixed_chi2": float(sum(cells[k]["fixed_chi2"] for k in cells)), "sum_fixed_ndf": int(sum(cells[k]["fixed_ndf"] for k in cells)),
            "sum_fixed_chi2_cells_used": float(sum(cells[k]["fixed_chi2"] for k in use)),
            "combined_delta1e4": combine([cells[k]["delta1e4"] for k in use], [cells[k]["err_delta1e4"] for k in use]),
            "combined_s": combine([cells[k]["s"] for k in use], [cells[k]["err_s"] for k in use])}


def pool_mass(pool, lo=0, n=None, m_mu=M_MU, form="dot"):
    """Generator-level pair mass of pool pairs lo to lo + n (all pairs by default).  pool: "n" pairs, arrays "gpt",
    "eta", "phi" holding the first muons then the second ones.  form "dot": 2 m^2 + 2 (E1 E2 - p1.p2)
    (ni_truth.pool_mass); "sum": the four-vector sum (ho_model.pool_mass).  Both cast to float64 first."""
    n0 = int(pool["n"])
    n = n0 - lo if n is None else n

    def a(k, s):
        return np.asarray(pool[k][s + lo:s + lo + n], dtype=np.float64)
    p1, p2, e1, e2, f1, f2 = a("gpt", 0), a("gpt", n0), a("eta", 0), a("eta", n0), a("phi", 0), a("phi", n0)
    mm = m_mu * m_mu
    if form == "sum":
        en1, en2 = np.sqrt((p1 * np.cosh(e1)) ** 2 + mm), np.sqrt((p2 * np.cosh(e2)) ** 2 + mm)
        px = p1 * np.cos(f1) + p2 * np.cos(f2)
        py = p1 * np.sin(f1) + p2 * np.sin(f2)
        pz = p1 * np.sinh(e1) + p2 * np.sinh(e2)
        return np.sqrt(np.maximum((en1 + en2) ** 2 - px ** 2 - py ** 2 - pz ** 2, 0.0))
    if form != "dot":
        raise ValueError("form is 'dot' or 'sum'")
    en1, en2 = np.sqrt(p1 * p1 * np.cosh(e1) ** 2 + mm), np.sqrt(p2 * p2 * np.cosh(e2) ** 2 + mm)
    return np.sqrt(np.clip(2.0 * mm + 2.0 * (en1 * en2 - p1 * p2 * (np.cos(f1 - f2) + np.sinh(e1) * np.sinh(e2))), 0.0, None))
