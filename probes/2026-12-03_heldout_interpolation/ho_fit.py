# -*- coding: utf-8 -*-
"""Fixed-template and closure fits of the held-out interpolation probe (probe, sandbox; numbers are not results).

Reads  ho_data.npz  (data OS / SS histograms) and D:/otus_program_data/probe_cache/heldout_2026-12-03/ho_<line>.npz
(model templates per cell, variant, line; fine mass grid x reconstructed pair-pT bins).
Per region, cell and variant:
  fixed fit   OS_i = sum_l N_l T_l,i + (k0 + k1 x_i) SS_i,  N_l, k0, k1 free, weighted least squares, variance
              = expectation + k_i^2 SS_i (+ template MC variance); two passes (pass 1: max(OS,1)).  chi2/ndf reported.
  closure fit the same plus a shift delta (every template's masses x (1+delta)) and a width scale s (each template stretched
              about its own pole), by morphing the fine-grid cumulative distribution.  Variance frozen at the
              best-fit expectation (re-frozen twice).  Errors: chi2 profile (Delta chi2 = 1, the other of delta, s re-minimised).
  combined    weighted mean over cells, error 1/sqrt(sum w), chi2 of the cells about it.
Upsilon lines: unit-weight gun templates are reweighted per cell and per line in reconstructed pair pT to the data's
background-subtracted pair-pT distribution in a +-2 sigma window around the line (sigma = half of the 16-84 percent range of
the V1 template; background = fitted (k0+k1x) SS-shaped; other lines' fitted leak subtracted; two iterations).  The
no-weight result is reported next to it (env HO_NOWEIGHT=1 reports only that).
Known answers (written before running):
  KA2a stretching with s = 1, delta = 0 returns a template to 1e-6 (relative to its maximum).
  KA2b pseudo-data built from the J/psi V1 model with masses scaled by 1.001 (file ho_Jpsi_scale.npz, made by ho_model.py with
       HO_MSCALE=1.001) and fitted with the unscaled templates gives delta = 10e-4 within 2 error bars, combined.
Predictions (2026-12-03, written before running; probability):
  P2 (0.6) V1 on J/psi: |delta| < 3e-4 in all 8 cells and s within 0.95-1.08.
  P4 (0.5) psi(2S) with V1: combined delta within +-3e-4 and combined s in 0.93-1.05.
  P5 (0.5) Upsilon(1S) with V1: combined delta within +-4e-4 and combined s in 0.93-1.07.
  P6 (0.6) for both held-out resonances the summed chi2 of the fixed-template fit is lower for V1 than for V0.
  P7 (0.7) V2 moves V1's combined delta and s by less than one standard error each.
  P8 (0.7, written 2026-12-03 before the centred-field run) with centred fields, V2c's combined delta is within one standard
       error of V1's for psi(2S) and for Upsilon, and the Z fixed-template chi2 of V2c stays below V1's 1422.
  (centred-field add-on: env HO_CENTRED=1 adds variants V2c, V2c_net, V2c_joint (fields_centred/ zonly_finegrid, zonly_network,
   joint_finegrid) next to V0, V1 and writes ho_fit_results_centred.json / ho_fit_curves_centred.npz; the old files are not touched.)
  KA3  V0 on J/psi: s > 1.04 in at least 6 of 8 cells; V0 on Z: combined delta about -6e-4 to -10e-4.
usage: python -B ho_fit.py   (env HO_NOWEIGHT=1 for the no-weight Upsilon variant only; HO_SMOKE=1 reads *_smoke files)
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import ho_common as H  # noqa: E402

SMOKE = os.environ.get("HO_SMOKE") == "1"
CENT = os.environ.get("HO_CENTRED") == "1"
TAG = "_smoke" if SMOKE else ""
OUTTAG = ("_centred" if CENT else "") + TAG
VARIANTS = ["V0", "V1", "V2c", "V2c_net", "V2c_joint"] if CENT else ["V0", "V1", "V2_honest", "V2_net"]
REGION_LINES = {"Jpsi": ["Jpsi"], "psi2S": ["psi2S"], "Ups": ["Y1S", "Y2S", "Y3S"], "Z": ["Z"]}
POLE = H.POLES
GROUPS = {"Jpsi": ((2, 3, 7, 8), (12, 13, 17, 18)), "psi2S": ((2, 3, 7, 8), (12, 13, 17, 18)), "Ups": ((2, 3, 7, 8), (12, 13, 17, 18)),
          "Z": ((4, 8, 9), (13, 14))}


def load_model(line, tag=TAG, suffix=""):
    z = np.load(os.path.join(H.CACHE, "ho_%s%s%s.npz" % (line, suffix, tag)))
    cells = [int(c) for c in z["cells"]]
    h = {v: z[v] for v in [str(x) for x in z["variants"]]}
    if CENT and not suffix:
        zc = np.load(os.path.join(H.CACHE, "ho_%s_centred%s.npz" % (line, tag)))
        h.update({str(v): zc[str(v)] for v in zc["variants"]})
    return {"cells": cells, "edges": z["edges"], "h": h}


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


DB, SB = (-50.0, 50.0), (0.6, 1.6)     # bounds on delta (1e-4) and s, written after the first run showed runaway fits in low-statistics
                                       # psi(2S) cells 17, 18 (s = 4, delta = -446e-4); a cell at a bound is excluded from the combination


def closure(os_, ss, fe, fh, t2, poles, de, x):
    """Best (delta, s) within the bounds DB, SB and profile errors."""
    f0 = fit_fixed(os_, ss, fe, fh, t2, poles, de, x)
    var = f0["var"]

    def mk(var):
        def fn(v):
            if not (DB[0] <= v[0] <= DB[1] and SB[0] <= v[1] <= SB[1]):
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
    out["hess_err"] = [float(sd0), float(ss0)]
    return out


def sigma68(fe, fh):
    c = np.cumsum(fh) / fh.sum()
    q = lambda p: np.interp(p, c, fe[1:])
    return 0.5 * (q(0.84) - q(0.16))


def build(region, variant_set, weight_pt):
    """Per cell data and templates; for Upsilon the pT-reweighted ones if weight_pt."""
    lines = REGION_LINES[region]
    ed = H.edges(region)
    fe = H.edges(region, fine=True)
    de = ed
    nb = ed.size - 1
    x = (0.5 * (ed[1:] + ed[:-1]) - 0.5 * (ed[0] + ed[-1])) / (0.5 * (ed[-1] - ed[0]))
    kind = H.REGIONS[region][4]
    cells_use = H.ONIA_CELLS if kind == "onia" else H.Z_CELLS
    dat = np.load(os.path.join(HERE, "ho_data.npz"))
    osd, ssd = dat[region + "_os"], dat[region + "_ss"]
    M = {l: load_model(l) for l in lines}
    centres = 0.5 * (ed[1:] + ed[:-1])
    out = {"cells": {}, "de": de, "x": x, "centres": centres}
    for c in cells_use:
        ic = {l: M[l]["cells"].index(c) for l in lines}
        os3, ss3 = osd[c], ssd[c]
        os_, ss = os3.sum(axis=0), ss3.sum(axis=0)
        # raw 2D templates per variant, line
        h2 = {v: {l: M[l]["h"][v][0][ic[l]] for l in lines} for v in variant_set}   # (NPT, nfine)
        w2 = {v: {l: M[l]["h"][v][1][ic[l]] for l in lines} for v in variant_set}
        poles = [POLE[l] for l in lines]
        fw = {l: np.ones(H.NPT) for l in lines}
        info = {}
        if weight_pt:
            for it in range(2):
                fh = np.vstack([(h2["V1"][l] * fw[l][:, None]).sum(axis=0) for l in lines])
                tot = fh.sum(axis=1)
                if (tot <= 0).any():
                    break
                fhn = fh / tot[:, None]
                t2 = np.zeros((len(lines), nb))
                f1 = fit_fixed(os_, ss, fe, fhn, t2, poles, de, x)
                p = f1["p"]
                L = len(lines)
                kk = p[L] + p[L + 1] * x
                for li, l in enumerate(lines):
                    sg = sigma68(fe, fhn[li])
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
                        hh = (h2["V1"][l2] * fw[l2][:, None])
                        leak += p[lj] * rebin(hh)[:, inw].sum(axis=1) / hh.sum()
                    sig = np.clip(os3[:, inw].sum(axis=1) - bkg - leak, 0.0, None)
                    mod = rebin(h2["V1"][l])[:, inw].sum(axis=1)
                    if sig.sum() <= 0 or mod.sum() <= 0:
                        continue
                    f = np.where(mod > 0, (sig / sig.sum()) / np.where(mod > 0, mod / mod.sum(), 1.0), 0.0)
                    fw[l] = f
                    info["sigma68_" + l] = float(sg)
        T, T2 = {}, {}
        for v in variant_set:
            fh = np.vstack([(h2[v][l] * fw[l][:, None]).sum(axis=0) for l in lines])
            f2 = np.vstack([(w2[v][l] * (fw[l] ** 2)[:, None]).sum(axis=0) for l in lines])
            tot = fh.sum(axis=1)
            T[v] = fh / tot[:, None]
            T2[v] = rebin(f2) / (tot[:, None] ** 2)
        out["cells"][c] = {"os": os_, "ss": ss, "T": T, "T2": T2, "poles": poles, "fw": {l: fw[l].tolist() for l in lines}, "info": info}
    out["fe"] = fe
    out["lines"] = lines
    return out


def combine(vals, errs):
    v, e = np.array(vals, float), np.array(errs, float)
    ok = np.isfinite(e) & (e > 0)
    w = 1.0 / e[ok] ** 2
    m = float((w * v[ok]).sum() / w.sum())
    return {"mean": m, "err": float(1.0 / np.sqrt(w.sum())), "chi2": float((w * (v[ok] - m) ** 2).sum()), "ndf": int(ok.sum() - 1)}


def run_region(region, weight_pt, variants=VARIANTS):
    B = build(region, variants, weight_pt)
    fe, de, x = B["fe"], B["de"], B["x"]
    res = {"variants": {}, "fw": {str(c): B["cells"][c]["fw"] for c in B["cells"]}, "info": {str(c): B["cells"][c]["info"] for c in B["cells"]}}
    curves = {}
    for v in variants:
        rc = {}
        for c, d in B["cells"].items():
            T, T2 = d["T"][v], d["T2"][v]
            f0 = fit_fixed(d["os"], d["ss"], fe, T, T2, d["poles"], de, x)
            cl = closure(d["os"], d["ss"], fe, T, T2, d["poles"], de, x)
            ndf = int(d["os"].size - (T.shape[0] + 2))
            rc[str(c)] = {"fixed_chi2": f0["chi2"], "fixed_ndf": ndf, "n_data": float(d["os"].sum()), **cl, "closure_ndf": ndf - 2}
            curves["%s_%s_%d_os" % (region, v, c)] = d["os"]
            curves["%s_%s_%d_mu" % (region, v, c)] = f0["mu"]
            curves["%s_%s_%d_bkg" % (region, v, c)] = f0["bkg"]
            curves["%s_%s_%d_var" % (region, v, c)] = f0["var"]
            L = T.shape[0]
            for li in range(L):
                curves["%s_%s_%d_line%d" % (region, v, c, li)] = f0["p"][li] * f0["tm"][li]
        res["variants"][v] = {"cells": rc, "sum_fixed_chi2": float(sum(rc[k]["fixed_chi2"] for k in rc)), "sum_fixed_ndf": int(sum(rc[k]["fixed_ndf"] for k in rc))}
    # a cell is excluded from the combination in every variant if any variant put it at a bound / gave no error
    excl = sorted({k for v in variants for k, x in res["variants"][v]["cells"].items()
                   if x["at_bound"] or not np.isfinite(x["err_delta1e4"]) or not np.isfinite(x["err_s"])}, key=int)
    res["excluded_cells"] = excl
    for v in variants:
        rc = res["variants"][v]["cells"]
        use = [k for k in rc if k not in excl]
        comb_d = combine([rc[k]["delta1e4"] for k in use], [rc[k]["err_delta1e4"] for k in use])
        comb_s = combine([rc[k]["s"] for k in use], [rc[k]["err_s"] for k in use])
        res["variants"][v].update({"combined_delta1e4": comb_d, "combined_s": comb_s})
        print(region, "w" if weight_pt else "-", v, "excl %s delta %.2f +- %.2f (chi2 %.1f/%d)  s %.4f +- %.4f (chi2 %.1f/%d)  fixed chi2 %.1f/%d" % (
            excl, comb_d["mean"], comb_d["err"], comb_d["chi2"], comb_d["ndf"], comb_s["mean"], comb_s["err"], comb_s["chi2"], comb_s["ndf"],
            res["variants"][v]["sum_fixed_chi2"], res["variants"][v]["sum_fixed_ndf"]), flush=True)
    res["curves_keys"] = list(curves)
    return res, curves


def ka2():
    """KA2a (identity) and KA2b (1.001-scaled J/psi V1 pseudo-data)."""
    out = {}
    B = build("Jpsi", ["V1"], False)
    fe, de, x = B["fe"], B["de"], B["x"]
    c0 = B["cells"][2]
    T = c0["T"]["V1"][0]
    t1 = morph(fe, T, 3.0969, 0.0, 1.0, de)
    t_ref = rebin(T)
    out["KA2a_max_rel_diff"] = float(np.abs(t1 - t_ref).max() / t_ref.max())
    sc = os.path.join(H.CACHE, "ho_Jpsi_scale%s.npz" % TAG)
    if os.path.exists(sc):
        Ms = load_model("Jpsi", suffix="_scale")
        rng = np.random.default_rng(20261310)
        rows = {}
        for c, d in B["cells"].items():
            ic = Ms["cells"].index(c)
            hs = Ms["h"]["V1"][0][ic].sum(axis=0)
            hs = hs / hs.sum()
            fit = fit_fixed(d["os"], d["ss"], fe, d["T"]["V1"], d["T2"]["V1"], d["poles"], de, x)
            p = fit["p"]
            ts = morph(fe, hs, 3.0969, 0.0, 1.0, de)
            pseudo = p[0] * ts + p[1] * d["ss"] + p[2] * d["ss"] * x
            pn = rng.poisson(pseudo).astype(float)
            r0 = closure(pseudo, d["ss"], fe, d["T"]["V1"], d["T2"]["V1"], d["poles"], de, x)
            r1 = closure(pn, d["ss"], fe, d["T"]["V1"], d["T2"]["V1"], d["poles"], de, x)
            rows[str(c)] = {"expectation": [r0["delta1e4"], r0["err_delta1e4"], r0["s"]], "poisson": [r1["delta1e4"], r1["err_delta1e4"], r1["s"]]}
        out["KA2b_cells"] = rows
        cd = combine([rows[k]["expectation"][0] for k in rows], [rows[k]["expectation"][1] for k in rows])
        cp = combine([rows[k]["poisson"][0] for k in rows], [rows[k]["poisson"][1] for k in rows])
        out["KA2b_combined_expectation"] = cd
        out["KA2b_combined_poisson"] = cp
        out["KA2b_met"] = bool(abs(cd["mean"] - 10.0) < 2 * cd["err"] and abs(cp["mean"] - 10.0) < 2 * cp["err"])
    out["KA2a_met"] = bool(out["KA2a_max_rel_diff"] < 1e-6)
    return out


def main():
    allres, curves = {}, {}
    nowt = os.environ.get("HO_NOWEIGHT") == "1"
    for region in ("Jpsi", "psi2S", "Z", "Ups"):
        if region == "Ups":
            for wt in ((False,) if nowt else (True, False)):
                r, cu = run_region(region, wt)
                key = "Ups_weighted" if wt else "Ups_noweight"
                allres[key] = r
                curves.update({k.replace("Ups_", key + "_", 1): v for k, v in cu.items()})
        else:
            r, cu = run_region(region, False)
            allres[region] = r
            curves.update(cu)
    if not CENT:
        allres["known_answers"] = ka2()
    json.dump(allres, open(os.path.join(HERE, "ho_fit_results%s.json" % OUTTAG), "w"), indent=1, default=float)
    np.savez_compressed(os.path.join(HERE, "ho_fit_curves%s.npz" % OUTTAG), **curves)
    if not CENT:
        print(json.dumps(allres["known_answers"], default=float)[:1500])


if __name__ == "__main__":
    main()
