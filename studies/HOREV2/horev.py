"""HOREV2: independent implementation of the held-out resonance fit (SPEC of HOREV1 payload)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
from scipy.optimize import minimize, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
INP = os.path.join(HERE, "payload", "inputs")

POLES = {"Jpsi": 3.0969, "psi2S": 3.6861, "Y1S": 9.4603, "Y2S": 10.02326, "Y3S": 10.3552, "Z": 91.1876}
REGIONS = {
    "Jpsi": dict(lo=2.70, hi=3.50, nb=160, lines=["Jpsi"], cells=[2, 3, 7, 8, 12, 13, 17, 18]),
    "psi2S": dict(lo=3.40, hi=4.00, nb=120, lines=["psi2S"], cells=[2, 3, 7, 8, 12, 13, 17, 18]),
    "Ups": dict(lo=8.90, hi=10.90, nb=100, lines=["Y1S", "Y2S", "Y3S"], cells=[2, 3, 7, 8, 12, 13, 17, 18]),
    "Z": dict(lo=60.0, hi=120.0, nb=120, lines=["Z"], cells=[4, 8, 9, 13, 14]),
}
DB = (-50.0, 50.0)
SB = (0.6, 1.6)

# id: (region, os file:key, ss file:key, weight ref or None, variants)
V_A = ["V1p", "B", "N", "N15", "N25", "Nfz", "Noff", "Nold", "N_alt", "N_nopass"]
V_B = ["B", "N", "N15", "N25", "Nfz", "Noff", "Nold"]
CONFIGS = {
    "A1": ("Jpsi", "ni:Jpsi_os", "ni:Jpsi_ss_all", None, V_A),
    "A2": ("psi2S", "ni:psi2S_os", "ni:psi2S_ss_all", None, V_A),
    "A3": ("Z", "gi:Z_os_all", "gi:Z_ss_all", None, V_B),
    "A4": ("Ups", "gi:Ups_os_all", "gi:Ups_ss_all", "N", V_B),
    "B1": ("Z", "gi:Z_os_all", "gi:Z_ss_all", None, ["N", "V1"]),
    "B2": ("Ups", "gi:Ups_os_all", "gi:Ups_ss_all", "N", ["N"]),
    "B3": ("Ups", "gi:Ups_os_all", "gi:Ups_ss_all", "V1", ["V1"]),
    "B4": ("Z", "gi:Z_os_glob", "gi:Z_ss_glob", None, ["N", "V1"]),
    "B5": ("Ups", "gi:Ups_os_glob", "gi:Ups_ss_glob", "N", ["N"]),
    "B6": ("Ups", "gi:Ups_os_glob", "gi:Ups_ss_glob", "V1", ["V1"]),
    "B7": ("Z", "gi:Z_os_glob", "gi:Z_ss_all", None, ["N", "V1"]),
    "B8": ("Ups", "gi:Ups_os_glob", "gi:Ups_ss_all", "N", ["N"]),
    "B9": ("Ups", "gi:Ups_os_glob", "gi:Ups_ss_all", "V1", ["V1"]),
}

_cache = {}


def _data(fkey):
    f, k = fkey.split(":")
    key = ("d", f)
    if key not in _cache:
        _cache[key] = np.load(os.path.join(INP, f + "_data.npz"))
    return np.asarray(_cache[key][k], dtype=np.float64)


def _templ(line):
    key = ("t", line)
    if key not in _cache:
        z = np.load(os.path.join(INP, "templates_%s.npz" % line))
        d = {"cells": [int(c) for c in z["cells"]], "variants": [str(v) for v in z["variants"]]}
        for v in d["variants"]:
            d[v] = np.asarray(z[v], dtype=np.float64)
        _cache[key] = d
    return _cache[key]


def geometry(region):
    r = REGIONS[region]
    nb = r["nb"]
    de = np.linspace(r["lo"], r["hi"], nb + 1)
    fe = np.linspace(r["lo"], r["hi"], 5 * nb + 1)
    c = 0.5 * (de[:-1] + de[1:])
    x = (c - 0.5 * (r["lo"] + r["hi"])) / (0.5 * (r["hi"] - r["lo"]))
    return de, fe, c, x


def rebin(a):
    sh = a.shape[:-1] + (a.shape[-1] // 5, 5)
    return a.reshape(sh).sum(axis=-1)


def raw_hists(region, cell, v):
    """h2, w2 lists over lines: each (14, nfine)"""
    h2, w2 = [], []
    for l in REGIONS[region]["lines"]:
        t = _templ(l)
        ic = t["cells"].index(cell)
        h2.append(t[v][0][ic])
        w2.append(t[v][1][ic])
    return h2, w2


def build_templates(h2, w2, fw=None):
    L = len(h2)
    if fw is None:
        fw = [np.ones(14) for _ in range(L)]
    fh = np.stack([(h2[l] * fw[l][:, None]).sum(axis=0) for l in range(L)])
    f2 = np.stack([(w2[l] * (fw[l] ** 2)[:, None]).sum(axis=0) for l in range(L)])
    tot = fh.sum(axis=1)
    if np.any(tot == 0):
        raise RuntimeError("zero template total")
    T = fh / tot[:, None]
    T2 = rebin(f2) / tot[:, None] ** 2
    return T, T2


def morph(fh, pole, d, s, de, fe):
    e = (1.0 + d) * (pole + s * (fe - pole))
    cum = np.concatenate([[0.0], np.cumsum(fh)])
    return np.diff(np.interp(de, e, cum))


def morph_all(T, poles, d, s, de, fe):
    return np.stack([morph(T[l], poles[l], d, s, de, fe) for l in range(T.shape[0])])


def solve(OS, SS, tm, var, x):
    L = tm.shape[0]
    cols = np.vstack([tm, SS[None, :], (SS * x)[None, :]])
    sw = 1.0 / np.sqrt(var)
    A = (cols * sw).T
    y = OS * sw
    sc = np.sqrt((A ** 2).sum(axis=0))
    sc = np.where(sc == 0, 1.0, sc)
    p = np.linalg.lstsq(A / sc, y, rcond=None)[0] / sc
    mu = cols.T @ p
    return p, mu


def fit_fixed(OS, SS, T, T2, poles, de, fe, x, d=0.0, s=1.0, var=None):
    L = T.shape[0]
    tm = morph_all(T, poles, d, s, de, fe)
    if var is not None:
        p, mu = solve(OS, SS, tm, var, x)
        var_out = var
    else:
        v = np.maximum(OS, 1.0)
        for _ in range(2):
            p, mu = solve(OS, SS, tm, v, x)
            k = p[L] + p[L + 1] * x
            v = np.maximum(mu, 1.0) + k ** 2 * SS + (p[:L, None] ** 2 * T2).sum(axis=0)
        var_out = v
    r = (OS - mu) / np.sqrt(var_out)
    return dict(p=p, mu=mu, var_out=var_out, chi2=float((r ** 2).sum()),
                bkg=(p[L] + p[L + 1] * x) * SS, lines=p[:L, None] * tm, tm=tm)


def make_fn(OS, SS, T, poles, de, fe, x, var):
    def fn(v):
        if v[0] < DB[0] or v[0] > DB[1] or v[1] < SB[0] or v[1] > SB[1]:
            return 1e12
        tm = morph_all(T, poles, v[0] * 1e-4, v[1], de, fe)
        p, mu = solve(OS, SS, tm, var, x)
        return float(((OS - mu) ** 2 / var).sum())
    return fn


def prof(fn, which, centre, scale, c0):
    lo_, hi_ = DB if which == 0 else SB
    grid = np.clip(centre + scale * np.linspace(-4, 4, 25), lo_, hi_)
    vals = np.empty(25)
    for i, g in enumerate(grid):
        if which == 0:
            r = minimize_scalar(lambda t: fn([g, t]), method="bounded", bounds=SB, options={"xatol": 1e-5})
        else:
            r = minimize_scalar(lambda t: fn([t, g]), method="bounded", bounds=DB, options={"xatol": 1e-4})
        vals[i] = r.fun
    vals = vals - min(c0, vals.min())
    sel = vals < 6.0
    if sel.sum() >= 3:
        a = np.polyfit(grid[sel] - centre, vals[sel], 2)
        err = 1.0 / np.sqrt(a[0]) if a[0] > 0 else np.nan
    else:
        err = np.nan
    lo = np.interp(1.0, vals[:13][::-1], grid[:13][::-1]) if vals[0] > 1 else np.nan
    hi = np.interp(1.0, vals[12:], grid[12:]) if vals[-1] > 1 else np.nan
    cross = 0.5 * (hi - lo) if (np.isfinite(lo) and np.isfinite(hi)) else np.nan
    return float(err), float(cross)


def closure(OS, SS, T, T2, poles, de, fe, x):
    L = T.shape[0]
    f0 = fit_fixed(OS, SS, T, T2, poles, de, fe, x)
    var = f0["var_out"]
    best = np.array([0.0, 1.0])
    for rnd in range(3):
        fn = make_fn(OS, SS, T, poles, de, fe, x, var)
        cands = []
        b0, b1 = best
        for st in ([b0, b1], [b0 + 8, b1], [b0 - 8, b1], [b0, 0.92 * b1], [b0, 1.08 * b1]):
            st = np.array(st, dtype=float)
            sim = np.array([st, st + [2.0, 0.0], st + [0.0, 0.02]])
            res = minimize(fn, st, method="Nelder-Mead",
                           options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 500, "initial_simplex": sim})
            cands.append((float(res.fun), np.array(res.x, dtype=float)))
        i = int(np.argmin([c[0] for c in cands]))  # first one in ties
        best = cands[i][1]
        var = fit_fixed(OS, SS, T, T2, poles, de, fe, x, d=best[0] * 1e-4, s=best[1])["var_out"]
    fn = make_fn(OS, SS, T, poles, de, fe, x, var)
    c0 = fn(best)
    at_bound = bool(min(best[0] - DB[0], DB[1] - best[0]) < 0.5 or min(best[1] - SB[0], SB[1] - best[1]) < 0.01)
    out = dict(delta1e4=float(best[0]), s=float(best[1]), chi2=float(c0), at_bound=at_bound,
               err_delta1e4=None, err_s=None, err_delta_cross=None, err_s_cross=None, hess_err=None)
    tm = morph_all(T, poles, best[0] * 1e-4, best[1], de, fe)
    p, mu = solve(OS, SS, tm, var, x)
    out.update(closure_yields=[float(u) for u in p[:L]], closure_k0=float(p[L]), closure_k1=float(p[L + 1]))
    if not at_bound:
        hd, hs = 1.0, 0.01
        b = best
        fdd = (fn(b + [hd, 0]) - 2 * c0 + fn(b - [hd, 0])) / hd ** 2
        fss = (fn(b + [0, hs]) - 2 * c0 + fn(b - [0, hs])) / hs ** 2
        fds = (fn(b + [hd, hs]) - fn(b + [hd, -hs]) - fn(b + [-hd, hs]) + fn(b - [hd, hs])) / (4 * hd * hs)
        Hm = np.array([[fdd, fds], [fds, fss]]) / 2
        try:
            cov = np.linalg.inv(Hm)
            sd0, ss0 = np.sqrt(abs(cov[0, 0])), np.sqrt(abs(cov[1, 1]))
        except np.linalg.LinAlgError:
            sd0, ss0 = 3.0, 0.03
        sd0 = min(sd0, 15.0)
        ss0 = min(ss0, 0.15)
        out["hess_err"] = [float(sd0), float(ss0)]
        ed, edc = prof(fn, 0, best[0], sd0, c0)
        es, esc = prof(fn, 1, best[1], ss0, c0)
        out.update(err_delta1e4=ed, err_s=es, err_delta_cross=edc, err_s_cross=esc)
    return out


def sigma68(fe, fh):
    c = np.cumsum(fh) / fh.sum()
    q = lambda pp: np.interp(pp, c, fe[1:])
    return 0.5 * (q(0.84) - q(0.16))


def pt_weights(region, cell, ref, OS, SS, os3, ss3, keep=None):
    de, fe, c, x = geometry(region)
    lines = REGIONS[region]["lines"]
    L = len(lines)
    h2, _ = raw_hists(region, cell, ref)
    fw = [np.ones(14) for _ in range(L)]
    last = {}
    for it in range(2):
        fh = np.stack([(h2[l] * fw[l][:, None]).sum(axis=0) for l in range(L)])
        tot = fh.sum(axis=1)
        if np.any(tot <= 0):
            break
        fhn = fh / tot[:, None]
        f = fit_fixed(OS, SS, fhn, np.zeros((L, len(c))), [POLES[l] for l in lines], de, fe, x)
        p = f["p"]
        kk = p[L] + p[L + 1] * x
        last = {}
        for li in range(L):
            sg = sigma68(fe, fhn[li])
            inw = np.abs(c - POLES[lines[li]]) < 2 * sg
            if inw.sum() < 2:
                continue
            Bw = (kk * SS)[inw].sum()
            ssw = ss3[:, inw].sum(axis=1)
            bkg = Bw * ssw / max(ssw.sum(), 1e-9)
            leak = np.zeros(14)
            for lj in range(L):
                if lj == li:
                    continue
                hh = h2[lj] * fw[lj][:, None]
                leak += p[lj] * rebin(hh)[:, inw].sum(axis=1) / hh.sum()
            sig = np.clip(os3[:, inw].sum(axis=1) - bkg - leak, 0, None)
            mod = rebin(h2[li])[:, inw].sum(axis=1)
            if sig.sum() <= 0 or mod.sum() <= 0:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                fw[li] = np.where(mod > 0, (sig / sig.sum()) / (mod / mod.sum()), 0.0)
            last[li] = (sig.copy(), mod.copy())
    return fw, last


def prep_cell(cid, cell):
    region, osk, ssk, ref, variants = CONFIGS[cid]
    os3 = _data(osk)[cell]
    ss3 = _data(ssk)[cell]
    return os3, ss3, os3.sum(axis=0), ss3.sum(axis=0)


def run_unit(args):
    """one (config, cell): returns dict variant -> result, plus curves, weights"""
    cid, cell = args
    region, osk, ssk, ref, variants = CONFIGS[cid]
    de, fe, c, x = geometry(region)
    lines = REGIONS[region]["lines"]
    poles = [POLES[l] for l in lines]
    L = len(lines)
    nb = REGIONS[region]["nb"]
    os3, ss3, OS, SS = prep_cell(cid, cell)
    fw = None
    ptw = None
    if ref is not None:
        fw, _ = pt_weights(region, cell, ref, OS, SS, os3, ss3)
        ptw = {l: [float(u) for u in fw[i]] for i, l in enumerate(lines)}
    res, curves = {}, {}
    curves["%s|os|%d" % (cid, cell)] = OS
    curves["%s|ss|%d" % (cid, cell)] = SS
    for v in variants:
        h2, w2 = raw_hists(region, cell, v)
        T, T2 = build_templates(h2, w2, fw)
        f0 = fit_fixed(OS, SS, T, T2, poles, de, fe, x)
        cl = closure(OS, SS, T, T2, poles, de, fe, x)
        r = dict(n_data=float(OS.sum()), fixed_chi2=f0["chi2"], fixed_ndf=nb - (L + 2),
                 fixed_yields=[float(u) for u in f0["p"][:L]], fixed_k0=float(f0["p"][L]),
                 fixed_k1=float(f0["p"][L + 1]), closure_ndf=nb - (L + 2) - 2)
        r.update(cl)
        res[v] = r
        pre = "%s|%s|%d|" % (cid, v, cell)
        curves[pre + "mu"] = f0["mu"]
        curves[pre + "bkg"] = f0["bkg"]
        curves[pre + "var"] = f0["var_out"]
        curves[pre + "lines"] = f0["lines"]
    return cid, cell, res, curves, ptw


def combine(v, e):
    v = np.asarray(v, float)
    e = np.asarray(e, float)
    ok = np.isfinite(e) & (e > 0)
    if ok.sum() == 0:
        return dict(mean=None, err=None, chi2=None, ndf=-1)
    w = 1 / e[ok] ** 2
    m = (w * v[ok]).sum() / w.sum()
    return dict(mean=float(m), err=float(1 / np.sqrt(w.sum())), chi2=float((w * (v[ok] - m) ** 2).sum()),
                ndf=int(ok.sum() - 1))
