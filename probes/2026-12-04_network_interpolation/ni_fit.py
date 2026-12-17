# -*- coding: utf-8 -*-
"""Fits of the interpolation with the network alone (probe, sandbox; numbers are not results).

Label: probe; my check (Fable), no second implementation.
The spectrum of each region is fitted exactly as on 2026-12-03 (ho_fit.py: fit_fixed, closure, combine are imported
and used unchanged):
    OS_i = sum_l N_l T_l,i + (k0 + k1 x_i) SS_i ;   closure: every template shifted by delta and stretched by s.
delta = 0 and s = 1 mean that the prediction is right.  New here: the templates (ni_model.py) and, for the
charmonium, the data under the rule "phi moved to the decay point, pairs that cannot be moved dropped" (ni_data.py).

Configurations
  J/psi, psi(2S)
    "rule, SS all"   data under the rule; background template = ALL same-sign pairs.     <- the one to read
    "rule, SS kept"  data under the rule; background template = same-sign pairs kept under the same track requirement
    "as stored"      data and same-sign pairs of 2026-12-03 (nothing moved, nothing dropped)
  Z                  as on 2026-12-03
  Upsilon            three lines fitted together; pair-pT weights per cell and line as on 2026-12-03, taken from the
                     variant named as reference (V1 for the two old variants, N for the network's); also unweighted
Why "SS all" is the one to read, decided before any fit from the counts alone (ni_data.json): only 8.9% (J/psi
region) and 16.3% (psi(2S) region) of the same-sign pairs pass the track requirement.  With the kept ones as
template the fit's own variance term k^2 SS is about 11 (J/psi) and 6 (psi(2S)) times what it is with all of them;
in the psi(2S) region, where the background is 38% of the core, the template's noise would then be the largest error.  The fit multiplies
the template by a free straight line in mass, which takes up any straight-line difference in shape between the two
templates; ss_ratio() tests in the data whether kept / all is a straight line in mass in every cell.  The other
template is fitted as well and the difference is reported.

Known answers (written before the first run, 2026-12-04):
  KF1  with the stored data of 2026-12-03 the variant V1 returns the per-cell delta and s stored in
       ho_fit_results.json: largest |difference| below 0.02 (delta, in 1e-4) and 2e-4 (s), in J/psi, psi(2S), Z and
       the weighted Upsilon fit.
Predictions (2026-12-04, before any fit; probability).  "N" is the main network model (fields of the 2 sigma68
window, direction term, the scale's own prior); combined values over the cells; charmonium in "rule, SS all".
  PF1 (0.6)  J/psi, N: |delta| < 1.0e-4 and s between 0.99 and 1.04.
  PF2 (0.5)  psi(2S), N: delta within +-2.0e-4, and s within 0.025 of the J/psi's.
  PF3 (0.5)  Upsilon (weighted), N: delta within +-1.5e-4 and s between 0.97 and 1.02.
  PF4 (0.6)  Z, N: |delta| < 0.5e-4 and s between 0.985 and 1.010.
  PF5 (0.6)  the fields of the frozen window (Nfz) give an s lower than N's by 0.010 to 0.030 in J/psi, psi(2S) and Upsilon.
  PF6 (0.6)  the direction term (N against Noff) moves delta and s of psi(2S) and of Upsilon by less than one standard error each.
  PF7 (0.6)  the scale's prior (N against Nold) moves delta by less than 0.3e-4 in all four regions.
  PF8 (0.5)  the summed chi2 of the fixed-template fit is lower for N than for the twelve parameters (V1p in psi(2S), V1 in Upsilon).
  PF9 (0.6)  psi(2S), N: taking the kept same-sign pairs as template moves delta by less than one standard error of
             that fit and s by less than 1.5; its errors are at least 1.5 times those of "SS all".
  PF10 (0.7) the bare kernel (B: no map, no field) gives delta between -6e-4 and -11e-4 in psi(2S) and in Upsilon, and s above 1.04.
  PF11 (0.6) ss_ratio(): kept / all against a straight line in mass has chi2/ndf below 1.5 in every cell of both charmonium regions.
usage: python -B ni_fit.py     (NI_SMOKE=1 reads the smoke templates; NI_WORKERS: processes, default 10)
       -> ni_fit_results.json, ni_fit_curves.npz
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HO = os.path.join(os.path.dirname(HERE), "2026-12-03_heldout_interpolation")
sys.path.insert(0, HO)
for _k in ("HO_SMOKE", "HO_CENTRED", "HO_NOWEIGHT"):
    os.environ.pop(_k, None)
import ho_common as H  # noqa: E402
import ho_fit as HF  # noqa: E402

SMOKE = os.environ.get("NI_SMOKE", "") == "1"
TAG = "_smoke" if SMOKE else ""
CACHE = "D:/otus_program_data/probe_cache/network_interpolation_2026-12-04"
NET = ["B", "N", "N15", "N25", "Nfz", "Noff", "Nold"]
CHARM = ["V1p"] + NET + ["N_alt", "N_nopass"]
LINES = HF.REGION_LINES
POLE = H.POLES


def load_model(line):
    z = np.load(os.path.join(CACHE, "ni_%s%s.npz" % (line, TAG)))
    return {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}


def build(region, variant_set, weight_pt, ref, osd, ssd, M):
    """ho_fit.build with the data arrays, the models and the reference variant of the Upsilon pT weights given."""
    lines = LINES[region]
    ed, fe = H.edges(region), H.edges(region, fine=True)
    nb = ed.size - 1
    x = (0.5 * (ed[1:] + ed[:-1]) - 0.5 * (ed[0] + ed[-1])) / (0.5 * (ed[-1] - ed[0]))
    cells_use = H.ONIA_CELLS if H.REGIONS[region][4] == "onia" else H.Z_CELLS
    centres = 0.5 * (ed[1:] + ed[:-1])
    out = {"cells": {}, "de": ed, "x": x, "centres": centres, "fe": fe, "lines": lines}
    for c in cells_use:
        ic = {l: M[l]["cells"].index(c) for l in lines}
        os3, ss3 = osd[c], ssd[c]
        os_, ss = os3.sum(axis=0), ss3.sum(axis=0)
        need = list(variant_set) + ([ref] if (weight_pt and ref not in variant_set) else [])
        h2 = {v: {l: M[l]["h"][v][0][ic[l]] for l in lines} for v in need}
        w2 = {v: {l: M[l]["h"][v][1][ic[l]] for l in lines} for v in need}
        poles = [POLE[l] for l in lines]
        fw = {l: np.ones(H.NPT) for l in lines}
        info = {}
        if weight_pt:
            for _ in range(2):
                fh = np.vstack([(h2[ref][l] * fw[l][:, None]).sum(axis=0) for l in lines])
                tot = fh.sum(axis=1)
                if (tot <= 0).any():
                    break
                fhn = fh / tot[:, None]
                f1 = HF.fit_fixed(os_, ss, fe, fhn, np.zeros((len(lines), nb)), poles, ed, x)
                p, L = f1["p"], len(lines)
                kk = p[L] + p[L + 1] * x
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
                        hh = h2[ref][l2] * fw[l2][:, None]
                        leak += p[lj] * HF.rebin(hh)[:, inw].sum(axis=1) / hh.sum()
                    sig = np.clip(os3[:, inw].sum(axis=1) - bkg - leak, 0.0, None)
                    mod = HF.rebin(h2[ref][l])[:, inw].sum(axis=1)
                    if sig.sum() <= 0 or mod.sum() <= 0:
                        continue
                    fw[l] = np.where(mod > 0, (sig / sig.sum()) / np.where(mod > 0, mod / mod.sum(), 1.0), 0.0)
                    info["sigma68_" + l] = float(sg)
        T, T2 = {}, {}
        for v in variant_set:
            fh = np.vstack([(h2[v][l] * fw[l][:, None]).sum(axis=0) for l in lines])
            f2 = np.vstack([(w2[v][l] * (fw[l] ** 2)[:, None]).sum(axis=0) for l in lines])
            tot = fh.sum(axis=1)
            T[v] = fh / tot[:, None]
            T2[v] = HF.rebin(f2) / (tot[:, None] ** 2)
        out["cells"][c] = {"os": os_, "ss": ss, "T": T, "T2": T2, "poles": poles, "fw": {l: fw[l].tolist() for l in lines}, "info": info}
    return out


def work(task):
    name, c, os_, ss, fe, T, T2, poles, de, x = task
    out = {}
    for v in T:
        f0 = HF.fit_fixed(os_, ss, fe, T[v], T2[v], poles, de, x)
        cl = HF.closure(os_, ss, fe, T[v], T2[v], poles, de, x)
        ndf = int(os_.size - (T[v].shape[0] + 2))
        out[v] = ({"fixed_chi2": f0["chi2"], "fixed_ndf": ndf, "n_data": float(os_.sum()), **cl, "closure_ndf": ndf - 2},
                  {"mu": f0["mu"], "bkg": f0["bkg"], "var": f0["var"], "lines": np.array([f0["p"][li] * f0["tm"][li] for li in range(T[v].shape[0])])})
    return name, c, out


def ss_ratio(D):
    """kept / all same-sign pairs against a straight line in mass, per cell (bins of 20 MeV; binomial errors)."""
    out = {}
    for reg in ("Jpsi", "psi2S"):
        ed = H.edges(reg)
        xc = HF.rebin((0.5 * (ed[1:] + ed[:-1]))[None, :], 4)[0] / 4.0
        rows = {}
        for c in H.ONIA_CELLS:
            k, a = HF.rebin(D[reg + "_ss"][c].sum(axis=0), 4), HF.rebin(D[reg + "_ss_all"][c].sum(axis=0), 4)
            ok = a >= 20
            p = np.clip(k[ok].sum() / a[ok].sum(), 1e-6, 1 - 1e-6)
            r, xx = k[ok] / a[ok], xc[ok] - xc[ok].mean()
            for _ in range(3):                                          # errors from the fitted line, not from the bin itself
                w = a[ok] / np.clip(p * (1.0 - p), 1e-6, None)
                A = np.vstack([np.ones(xx.size), xx]).T
                co = np.linalg.lstsq(A * np.sqrt(w)[:, None], r * np.sqrt(w), rcond=None)[0]
                p = np.clip(A @ co, 1e-4, 1 - 1e-4)
            chi = float((w * (r - A @ co) ** 2).sum())
            cov = np.linalg.inv((A * w[:, None]).T @ A)
            rows[str(c)] = {"kept": float(k.sum()), "all": float(a.sum()), "fraction": float(k.sum() / a.sum()), "slope_per_GeV": float(co[1]),
                            "slope_error": float(np.sqrt(cov[1, 1])), "chi2": chi, "ndf": int(ok.sum() - 2)}
        out[reg] = rows
    return out


def main():
    t0 = time.time()
    D = dict(np.load(os.path.join(HERE, "ni_data.npz")))
    D0 = dict(np.load(os.path.join(HO, "ho_data.npz")))
    M = {l: load_model(l) for ls in LINES.values() for l in ls}
    have = lambda vs, reg: [v for v in vs if all(v in M[l]["h"] for l in LINES[reg])]
    conf = []
    for reg in ("Jpsi", "psi2S"):
        conf.append((reg + "|rule, SS all", reg, have(CHARM, reg), False, None, D[reg + "_os"], D[reg + "_ss_all"]))
        conf.append((reg + "|rule, SS kept", reg, have(["V1p", "N"], reg), False, None, D[reg + "_os"], D[reg + "_ss"]))
        conf.append((reg + "|as stored", reg, have(["V0", "V1", "N_nopass"], reg), False, None, D0[reg + "_os"], D0[reg + "_ss"]))
    conf.append(("Z", "Z", have(["V0", "V1"] + NET, "Z"), False, None, D0["Z_os"], D0["Z_ss"]))
    conf.append(("Ups|weighted, reference V1", "Ups", have(["V0", "V1"], "Ups"), True, "V1", D0["Ups_os"], D0["Ups_ss"]))
    conf.append(("Ups|weighted", "Ups", have(NET, "Ups"), True, "N", D0["Ups_os"], D0["Ups_ss"]))
    conf.append(("Ups|no weight", "Ups", have(["V1", "N"], "Ups"), False, None, D0["Ups_os"], D0["Ups_ss"]))
    tasks, meta = [], {}
    for name, reg, vs, wt, ref, osd, ssd in conf:
        B = build(reg, vs, wt, ref, osd, ssd, M)
        meta[name] = {"region": reg, "variants": vs, "weight_pt": wt, "reference": ref, "os": {c: B["cells"][c]["os"] for c in B["cells"]},
                      "ss": {c: B["cells"][c]["ss"] for c in B["cells"]}, "fw": {str(c): B["cells"][c]["fw"] for c in B["cells"]}}
        for c, d in B["cells"].items():
            tasks.append((name, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]))
    print("%d cell fits in %d configurations" % (len(tasks), len(conf)), flush=True)
    got = {}
    with ProcessPoolExecutor(int(os.environ.get("NI_WORKERS", "10"))) as ex:
        for name, c, out in ex.map(work, tasks):
            got.setdefault(name, {})[c] = out
    res, curves = {"configurations": {}}, {}
    for ci, (name, reg, vs, wt, ref, _, _) in enumerate(conf):
        cells = got[name]
        rv = {v: {"cells": {str(c): cells[c][v][0] for c in cells}} for v in vs}
        excl = sorted({str(c) for v in vs for c in cells if cells[c][v][0]["at_bound"] or not np.isfinite(cells[c][v][0]["err_delta1e4"])
                       or not np.isfinite(cells[c][v][0]["err_s"])}, key=int)
        for v in vs:
            rc = rv[v]["cells"]
            use = [k for k in rc if k not in excl]
            rv[v].update({"sum_fixed_chi2": float(sum(rc[k]["fixed_chi2"] for k in rc)), "sum_fixed_ndf": int(sum(rc[k]["fixed_ndf"] for k in rc)),
                          "sum_fixed_chi2_cells_used": float(sum(rc[k]["fixed_chi2"] for k in use)),
                          "combined_delta1e4": HF.combine([rc[k]["delta1e4"] for k in use], [rc[k]["err_delta1e4"] for k in use]),
                          "combined_s": HF.combine([rc[k]["s"] for k in use], [rc[k]["err_s"] for k in use])})
            cd, cs = rv[v]["combined_delta1e4"], rv[v]["combined_s"]
            print("%-28s %-9s excl %-10s delta %+6.2f +- %.2f (chi2 %5.1f/%d)  s %.4f +- %.4f (chi2 %5.1f/%d)  fixed chi2 %7.1f/%d"
                  % (name, v, ",".join(excl) or "-", cd["mean"], cd["err"], cd["chi2"], cd["ndf"], cs["mean"], cs["err"], cs["chi2"], cs["ndf"],
                     rv[v]["sum_fixed_chi2"], rv[v]["sum_fixed_ndf"]), flush=True)
            for c in cells:
                for k, a in cells[c][v][1].items():
                    curves["%d|%s|%d|%s" % (ci, v, c, k)] = a
        for c in cells:
            curves["%d|os|%d" % (ci, c)], curves["%d|ss|%d" % (ci, c)] = meta[name]["os"][c], meta[name]["ss"][c]
        res["configurations"][name] = {"index": ci, "region": reg, "weight_pt": wt, "reference": ref, "excluded_cells": excl, "variants": rv, "fw": meta[name]["fw"]}
    res["ss_kept_over_all"] = ss_ratio(D)
    # ---- known answer KF1
    old = json.load(open(os.path.join(HO, "ho_fit_results.json")))
    kf, worst = {}, [0.0, 0.0]
    for name, key in (("Jpsi|as stored", "Jpsi"), ("psi2S|as stored", "psi2S"), ("Z", "Z"), ("Ups|weighted, reference V1", "Ups_weighted")):
        if name not in res["configurations"] or "V1" not in res["configurations"][name]["variants"]:
            continue
        a, b = res["configurations"][name]["variants"]["V1"]["cells"], old[key]["variants"]["V1"]["cells"]
        dd = max(abs(a[k]["delta1e4"] - b[k]["delta1e4"]) for k in a)
        ds = max(abs(a[k]["s"] - b[k]["s"]) for k in a)
        kf[name] = {"largest_difference_delta1e4": dd, "largest_difference_s": ds}
        worst = [max(worst[0], dd), max(worst[1], ds)]
    res["known_answers"] = {"KF1": {"by_configuration": kf, "pass": bool(kf and worst[0] < 0.02 and worst[1] < 2e-4)}}
    res["wall_s"] = time.time() - t0
    json.dump(res, open(os.path.join(HERE, "ni_fit_results%s.json" % TAG), "w", encoding="utf-8"), indent=1, default=float)
    np.savez_compressed(os.path.join(HERE, "ni_fit_curves%s.npz" % TAG), **curves)
    print("KF1: " + json.dumps(res["known_answers"]["KF1"], default=float))
    print("kept / all same-sign pairs against a straight line, chi2/ndf by cell: " + json.dumps(
        {r: {c: "%.1f/%d" % (v["chi2"], v["ndf"]) for c, v in rows.items()} for r, rows in res["ss_kept_over_all"].items()}))
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
