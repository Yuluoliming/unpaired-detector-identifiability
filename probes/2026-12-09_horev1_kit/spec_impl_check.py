# -*- coding: utf-8 -*-
"""A compact implementation written from the TEXT of SPEC.md (sections 3-5), only to test that the text reproduces the existing numbers.
Author is the same session that wrote the SPEC (not independent).  Runs a few configurations and compares with reference_results.json.
usage: python -B spec_impl_check.py [ids...]   -> spec_impl_check.json"""
import json, os, sys, time
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
PL = os.path.join(os.path.dirname(os.path.dirname(HERE)), "task_book", "HOREV1_payload", "inputs")
REG = {"Jpsi": (2.70, 3.50, 0.005, ["Jpsi"], (2, 3, 7, 8, 12, 13, 17, 18)), "psi2S": (3.40, 4.00, 0.005, ["psi2S"], (2, 3, 7, 8, 12, 13, 17, 18)),
       "Ups": (8.90, 10.90, 0.020, ["Y1S", "Y2S", "Y3S"], (2, 3, 7, 8, 12, 13, 17, 18)), "Z": (60.0, 120.0, 0.5, ["Z"], (4, 8, 9, 13, 14))}
POLE = {"Jpsi": 3.0969, "psi2S": 3.6861, "Y1S": 9.4603, "Y2S": 10.02326, "Y3S": 10.3552, "Z": 91.1876}
NET = ["B", "N", "N15", "N25", "Nfz", "Noff", "Nold"]; CH = ["V1p"] + NET + ["N_alt", "N_nopass"]
CFG = {"A1": ("Jpsi", "ni:Jpsi_os", "ni:Jpsi_ss_all", None, CH), "A2": ("psi2S", "ni:psi2S_os", "ni:psi2S_ss_all", None, CH), "A3": ("Z", "gi:Z_os_all", "gi:Z_ss_all", None, NET),
       "A4": ("Ups", "gi:Ups_os_all", "gi:Ups_ss_all", "N", NET), "B3": ("Ups", "gi:Ups_os_all", "gi:Ups_ss_all", "V1", ["V1"]), "B4": ("Z", "gi:Z_os_glob", "gi:Z_ss_glob", None, ["N", "V1"]),
       "B8": ("Ups", "gi:Ups_os_glob", "gi:Ups_ss_all", "N", ["N"])}
DB, SB = (-50.0, 50.0), (0.6, 1.6)

def rebin(a): return a.reshape(a.shape[:-1] + (-1, 5)).sum(axis=-1)
def morph(fh, pole, d, s, fe, de):
    e = (1 + d) * (pole + s * (fe - pole)); cum = np.concatenate([[0.0], np.cumsum(fh)]); return np.diff(np.interp(de, e, cum))
def solve(OS, SS, tm, var, x):
    cols = np.vstack([tm, SS, SS * x]); sw = 1 / np.sqrt(var); A = (cols * sw).T; y = OS * sw
    sc = np.sqrt((A * A).sum(axis=0)); sc[sc == 0] = 1.0
    p = np.linalg.lstsq(A / sc, y, rcond=None)[0] / sc
    return p, cols.T @ p
def fixed(OS, SS, T, T2, poles, fe, de, x, d=0.0, s=1.0, var=None):
    L = T.shape[0]; tm = np.vstack([morph(T[l], poles[l], d, s, fe, de) for l in range(L)])
    if var is None:
        v = np.maximum(OS, 1.0)
        for _ in range(2):
            p, mu = solve(OS, SS, tm, v, x); k = p[L] + p[L + 1] * x
            v = np.maximum(mu, 1.0) + k * k * SS + (p[:L, None] ** 2 * T2).sum(axis=0)
        vo = v
    else:
        vo = var; p, mu = solve(OS, SS, tm, var, x)
    return {"chi2": float((((OS - mu) / np.sqrt(vo)) ** 2).sum()), "p": p, "mu": mu, "var": vo}
def sigma68(fe, fh):
    c = np.cumsum(fh) / fh.sum(); q = lambda p: np.interp(p, c, fe[1:]); return 0.5 * (q(0.84) - q(0.16))
def weights(h2, os3, ss3, lines, ref, fe, de, x, cen):
    L = len(lines); poles = [POLE[l] for l in lines]; fw = {l: np.ones(14) for l in lines}; nb = de.size - 1
    OS, SS = os3.sum(axis=0), ss3.sum(axis=0)
    for it in range(2):
        fh = np.vstack([(h2[ref][l] * fw[l][:, None]).sum(axis=0) for l in lines]); tot = fh.sum(axis=1)
        if (tot <= 0).any(): break
        fhn = fh / tot[:, None]; f1 = fixed(OS, SS, fhn, np.zeros((L, nb)), poles, fe, de, x); p = f1["p"]; kk = p[L] + p[L + 1] * x
        for li, l in enumerate(lines):
            sg = sigma68(fe, fhn[li]); inw = np.abs(cen - POLE[l]) < 2 * sg
            if inw.sum() < 2: continue
            Bw = (kk * SS)[inw].sum(); ssw = ss3[:, inw].sum(axis=1); bkg = Bw * ssw / max(ssw.sum(), 1e-9); leak = np.zeros(14)
            for lj, l2 in enumerate(lines):
                if lj != li:
                    hh = h2[ref][l2] * fw[l2][:, None]; leak += p[lj] * rebin(hh)[:, inw].sum(axis=1) / hh.sum()
            sig = np.clip(os3[:, inw].sum(axis=1) - bkg - leak, 0, None); mod = rebin(h2[ref][l])[:, inw].sum(axis=1)
            if sig.sum() <= 0 or mod.sum() <= 0: continue
            fw[l] = np.where(mod > 0, (sig / sig.sum()) / np.where(mod > 0, mod / mod.sum(), 1.0), 0.0)
    return fw
def closure(OS, SS, T, T2, poles, fe, de, x):
    var = fixed(OS, SS, T, T2, poles, fe, de, x)["var"]; L = T.shape[0]
    def mk(var):
        def fn(v):
            if not (DB[0] <= v[0] <= DB[1] and SB[0] <= v[1] <= SB[1]): return 1e12
            tm = np.vstack([morph(T[l], poles[l], v[0] * 1e-4, v[1], fe, de) for l in range(L)]); p, mu = solve(OS, SS, tm, var, x)
            return float((((OS - mu) ** 2) / var).sum())
        return fn
    best = np.array([0.0, 1.0])
    for rd in range(3):
        fn = mk(var); cands = []
        for st in ([best[0], best[1]], [best[0] + 8, best[1]], [best[0] - 8, best[1]], [best[0], best[1] * 0.92], [best[0], best[1] * 1.08]):
            st = np.array(st); r = minimize(fn, st, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 500, "initial_simplex": np.array([st, st + [2.0, 0.0], st + [0.0, 0.02]])})
            cands.append((r.fun, r.x))
        best = min(cands, key=lambda t: t[0])[1]; var = fixed(OS, SS, T, T2, poles, fe, de, x, best[0] * 1e-4, best[1])["var"]
    fn = mk(var); c0 = fn(best)
    out = {"delta1e4": float(best[0]), "s": float(best[1]), "chi2": c0, "at_bound": bool(min(best[0] - DB[0], DB[1] - best[0]) < 0.5 or min(best[1] - SB[0], SB[1] - best[1]) < 0.01)}
    if out["at_bound"]:
        out.update({"err_delta1e4": None, "err_s": None}); return out
    hd, hs = 1.0, 0.01
    fdd = (fn(best + [hd, 0]) - 2 * c0 + fn(best - [hd, 0])) / hd ** 2; fss = (fn(best + [0, hs]) - 2 * c0 + fn(best - [0, hs])) / hs ** 2
    fds = (fn(best + [hd, hs]) - fn(best + [hd, -hs]) - fn(best + [-hd, hs]) + fn(best - [hd, hs])) / (4 * hd * hs)
    Hm = np.array([[fdd, fds], [fds, fss]]) / 2
    try:
        cov = np.linalg.inv(Hm); sd0, ss0 = np.sqrt(abs(cov[0, 0])), np.sqrt(abs(cov[1, 1]))
    except np.linalg.LinAlgError: sd0, ss0 = 3.0, 0.03
    sd0, ss0 = min(sd0, 15.0), min(ss0, 0.15)
    def prof(which, centre, scale):
        lo_, hi_ = DB if which == 0 else SB; grid = np.clip(centre + scale * np.linspace(-4, 4, 25), lo_, hi_); vals = []
        for g in grid:
            if which == 0: vals.append(minimize_scalar(lambda t: fn(np.array([g, t])), bounds=SB, method="bounded", options={"xatol": 1e-5}).fun)
            else: vals.append(minimize_scalar(lambda t: fn(np.array([t, g])), bounds=DB, method="bounded", options={"xatol": 1e-4}).fun)
        vals = np.array(vals) - min(c0, min(vals)); sel = vals < 6.0
        if sel.sum() >= 3:
            a = np.polyfit(grid[sel] - centre, vals[sel], 2); return float(1 / np.sqrt(a[0])) if a[0] > 0 else None
        return None
    out["err_delta1e4"], out["err_s"] = prof(0, best[0], sd0), prof(1, best[1], ss0)
    return out
def job(a):
    cid, c, OS, SS, T, T2, poles, fe, de, x = a
    return cid, c, {v: (fixed(OS, SS, T[v], T2[v], poles, fe, de, x)["chi2"], closure(OS, SS, T[v], T2[v], poles, fe, de, x)) for v in T}
def main():
    ids = sys.argv[1:] or list(CFG)
    D = {"ni": np.load(os.path.join(PL, "ni_data.npz")), "gi": np.load(os.path.join(PL, "gi_data.npz"))}
    ref = json.load(open(os.path.join(HERE, "reference_results.json")))
    tasks = []
    for cid in ids:
        reg, ok, sk, rv, vs = CFG[cid]; lo, hi, w, lines, cells = REG[reg]; nb = int(round((hi - lo) / w))
        de = np.linspace(lo, hi, nb + 1); fe = np.linspace(lo, hi, 5 * nb + 1); cen = 0.5 * (de[1:] + de[:-1]); x = (cen - 0.5 * (lo + hi)) / (0.5 * (hi - lo))
        M = {}
        for l in lines:
            z = np.load(os.path.join(PL, "templates_%s.npz" % l)); M[l] = ([int(c) for c in z["cells"]], {str(v): z[str(v)] for v in z["variants"]})
        osd, ssd = D[ok.split(":")[0]][ok.split(":")[1]], D[sk.split(":")[0]][sk.split(":")[1]]
        for c in cells:
            os3, ss3 = osd[c], ssd[c]; OS, SS = os3.sum(axis=0), ss3.sum(axis=0)
            need = list(vs) + ([rv] if rv and rv not in vs else [])
            h2 = {v: {l: M[l][1][v][0][M[l][0].index(c)] for l in lines} for v in need}; w2 = {v: {l: M[l][1][v][1][M[l][0].index(c)] for l in lines} for v in need}
            fw = weights(h2, os3, ss3, lines, rv, fe, de, x, cen) if rv else {l: np.ones(14) for l in lines}
            T, T2 = {}, {}
            for v in vs:
                fh = np.vstack([(h2[v][l] * fw[l][:, None]).sum(axis=0) for l in lines]); f2 = np.vstack([(w2[v][l] * (fw[l] ** 2)[:, None]).sum(axis=0) for l in lines]); tot = fh.sum(axis=1)
                T[v] = fh / tot[:, None]; T2[v] = rebin(f2) / tot[:, None] ** 2
            tasks.append((cid, c, OS, SS, T, T2, [POLE[l] for l in lines], fe, de, x))
    t0 = time.time(); got = {}
    with ProcessPoolExecutor(4) as ex:
        for cid, c, out in ex.map(job, tasks): got.setdefault(cid, {})[c] = out
    rep = {}
    for cid in ids:
        worst = {"fixed_chi2": 0.0, "delta_in_err": 0.0, "s_in_err": 0.0, "chi2": 0.0, "err_rel": 0.0}; nan_ok = True
        for c, out in got[cid].items():
            for v, (fc, cl) in out.items():
                r = ref["configurations"][cid]["variants"][v]["cells"][str(c)]
                worst["fixed_chi2"] = max(worst["fixed_chi2"], abs(fc - r["fixed_chi2"]))
                worst["chi2"] = max(worst["chi2"], abs(cl["chi2"] - r["chi2"]))
                ed = r["err_delta1e4"]; es = r["err_s"]
                if ed is not None and es is not None:
                    worst["delta_in_err"] = max(worst["delta_in_err"], abs(cl["delta1e4"] - r["delta1e4"]) / ed); worst["s_in_err"] = max(worst["s_in_err"], abs(cl["s"] - r["s"]) / es)
                    if cl["err_delta1e4"] is not None and cl["err_s"] is not None:
                        worst["err_rel"] = max(worst["err_rel"], abs(cl["err_delta1e4"] - ed) / ed, abs(cl["err_s"] - es) / es)
                nan_ok &= ((cl["err_delta1e4"] is None) == (r["err_delta1e4"] is None)) and ((cl["err_s"] is None) == (r["err_s"] is None)) and cl["at_bound"] == r["at_bound"]
        rep[cid] = dict(worst, nan_and_bound_pattern_identical=bool(nan_ok))
    json.dump(rep, open(os.path.join(HERE, "spec_impl_check.json"), "w"), indent=1)
    for k, v in rep.items(): print(k, v)
    print("wall %.0f s" % (time.time() - t0))
if __name__ == "__main__": main()
