# -*- coding: utf-8 -*-
"""Coarser control bins: does the excess survive, or is it the template's per-bin scatter?

kctrl.py puts the whole J/psi excess in the control rows (395.0/320 = 1.23) and kctrl3.py shows it follows the
same-sign template's local over-dispersion (r = 0.89).  This script separates that reading from a smooth shape
mismatch by merging the control bins of the adopted solution's own arrays:

  f = 1, 2, 4 bins per merged row, within each side of the window (the two sides are found from the x spacing, the
  same rule kctrl2.py needed), then a full refit of the twelve parameters from the f = 1 solution.

Why this discriminates.  A smooth mismatch of relative size s amplifies chi2 by s^2 * (counts per row), so cruder
bins make chi2 per row GROW.  A chi2 excess carried by the template's own Poisson scatter shrinks as the merged row
holds more entries (the scatter of the merged template falls as 1/sqrt(f)), so chi2 per row FALLS toward 1.

Predictions, written before the run:
  P1 (template scatter): control chi2 per row falls monotonically toward 1.  J/psi 1.234 -> 1.05 to 1.20 at f=2 ->
     0.95 to 1.10 at f=4; Z 1.097 -> 1.00 to 1.10 -> 0.95 to 1.10.
  P2 (shape mismatch): it stays at or above the f=1 value and grows roughly with f (J/psi ~4.9 at f=4).
  P3 (parameters): every parameter stays within 0.5 sigma of the f=1 solution for f <= 4, as the smoothed-template
     refit did (0.52 sigma).

chi2 per row, not chi2, is the quantity to compare: merging rows changes the row count.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import kfit as K
import bg_like as L


def sides(x):
    """Split a control-region x array into the two sides of the window (kctrl2.py's spacing rule)."""
    dx = np.diff(x)
    cut = np.flatnonzero(dx > 3.0 * np.median(dx))
    if cut.size == 0:
        return [(0, x.size)]
    i = int(cut[0]) + 1
    return [(0, i), (i, x.size)]


def merge(x, *arrs, f=1):
    """Average x and sum the arrays inside groups of f consecutive bins of each side."""
    out_x, out_a = [], [[] for _ in arrs]
    for a, b in sides(x):
        for s in range(a, b, f):
            t = min(s + f, b)
            out_x.append(float(x[s:t].mean()))
            for acc, arr in zip(out_a, arrs):
                acc.append(float(np.sum(arr[s:t])))
    return np.array(out_x), [np.array(a) for a in out_a]


def rebin(res, recs, data, f):
    out = []
    for k, c in enumerate(K.CELLS[res]):
        rec = dict(recs[k])
        x, (sc, fc, dc) = merge(rec["xc"], rec["sc"], rec["fc"], data[c]["dc"], f=f)
        rec["xc"], rec["sc"], rec["fc"] = x, sc, fc
        data[c]["dc"] = dc
        out.append(rec)
    return out


def blocks(res, recs, data, par, C4):
    theta, Lr, per = K.unpack(par, res)
    fw, mean, var, chg, M = K.model_moments(theta, res, *K._model_cache[res])
    tot = {"ctrl": 0.0, "win": 0.0, "tail": 0.0, "theta": float(np.sum((theta / K.PRIOR) ** 2)), "yield": 0.0}
    nrow = {"ctrl": 0, "win": 0}
    for k, c in enumerate(K.CELLS[res]):
        rec, dat = recs[k], data[c]
        N_m, N_c, k0, k1 = per[c]
        kv = k0 + k1 * rec["xc"]
        sd = np.sqrt(np.maximum(dat["dc"], 1.0) + np.maximum(kv, 0.0) ** 2 * rec["sc"])
        r = (dat["dc"] - (rec["fc"] * N_c + kv * rec["sc"])) / sd
        tot["ctrl"] += float(r @ r)
        nrow["ctrl"] += int(r.size)
        N_mw = fw[c] * N_m
        p = L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=K.MRES[res])
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        d4 = np.array([dat["n_tot"] - pred_w, dat["mom"][0] - p["mean"], dat["mom"][1] - p["var"],
                       dat["mom"][2] - p["charge"]])
        w4 = np.linalg.solve(C4[k], d4)
        tot["win"] += float(w4 @ w4)
        nrow["win"] += 4
        tot["tail"] += float(((N_c - N_m) / max(0.20 * float(rec["fit"]["N_m"]), 1.0)) ** 2)
    return tot, nrow


def main():
    rep = {}
    for res, fname in (("J", "data_fit_floor_J.json"), ("Z", "data_fit_floor_Z.json")):
        K.MEAN_FLOOR[res] = K.MEAN_FLOOR_MEASURED[res]
    recs0 = K.layer_arrays()
    K._model_cache = {}
    rep = {}
    for res, fname in (("J", "data_fit_floor_J.json"), ("Z", "data_fit_floor_Z.json")):
        base, der, S = K.model(res)
        K._model_cache[res] = (base, der, S)
        blob = json.load(open(os.path.join(HERE, fname), encoding="utf-8"))
        par0 = np.array(blob["par"], float)
        data0 = K.data_four(res)
        for c, r in zip(K.CELLS[res], recs0[res]):
            data0[c]["dc"] = r["dc"].copy()
        N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[res], recs0[res])}
        entry = {"f": {}, "chi2_sol_adopted": blob["chi2_sol"]}
        for f in (1, 2, 4):
            data = {c: {"n_tot": float(data0[c]["n_tot"]), "mom": np.array(data0[c]["mom"], float),
                        "dc": np.array(data0[c]["dc"], float).copy()} for c in K.CELLS[res]}
            recs = rebin(res, recs0[res], data, f)
            out = K.fit2(par0, res, recs, data, base, der, S, N_m0, iters=60, tol=1e-8)
            C4 = K.whiteners(out["par"], res, recs, data, base, der, S)
            tot, nrow = blocks(res, recs, data, out["par"], C4)
            dth = (out["par"][:12] - par0[:12]) / np.sqrt(np.maximum(np.diag(out["cov_sol"])[:12], 1e-300))
            entry["f"][str(f)] = {"ctrl": tot["ctrl"], "ctrl_rows": nrow["ctrl"],
                                  "ctrl_per_row": tot["ctrl"] / nrow["ctrl"],
                                  "win": tot["win"], "tail": tot["tail"], "theta": tot["theta"],
                                  "chi2_sol": out["chi2_sol"], "ndf": out["ndf"],
                                  "nrow": out["nrow"], "dpar_sigma": dth.tolist(),
                                  "max_dpar_sigma": float(np.max(np.abs(dth[12:])) if dth.size > 12 else 0.0),
                                  "max_dtheta_sigma": float(np.max(np.abs(dth[:12])))}
            e = entry["f"][str(f)]
            print("%s f=%d  ctrl %7.1f / %3d = %.3f   win %6.2f   chi2_sol %.2f ndf %d = %.3f   max|dtheta|/sig %.2f"
                  % (res, f, e["ctrl"], e["ctrl_rows"], e["ctrl_per_row"], e["win"], e["chi2_sol"], e["ndf"],
                     e["chi2_sol"] / e["ndf"], e["max_dtheta_sigma"]), flush=True)
            print("    dtheta/sigma", np.round(dth[:12], 2).tolist(), flush=True)
        rep[res] = entry
    json.dump(rep, open(os.path.join(HERE, "kctrl4.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kctrl4.json")


if __name__ == "__main__":
    main()
