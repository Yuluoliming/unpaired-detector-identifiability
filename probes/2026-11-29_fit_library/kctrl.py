# -*- coding: utf-8 -*-
"""Where the J/psi fit's excess chi2 sits: the control-region rows, not the window moments.

The twelve-parameter fit on the data closes on Z (chi2/ndf 1.060) and does not on J/psi (1.281 with the mean-row
floor, which zeroes the window-mean block).  This script decomposes the residuals of the reported solutions by row
block and, inside the control block, by cell and by side, then asks whether the linear background (k0 + k1 x) times
the same-sign template can be improved by one more shape term x^2 -- the check the systematic table still lists as
"the k2 term".

The k2 test is a diagnostic only: the background model was fixed as first order on 2026-11-28, so a change is a
design change, and the numbers here only say how much a change would buy and how far it would move the twelve
parameters.

Rows of the fit (kfit.residuals), in order: per cell the control bins, then the 4x4 window block, then the tail
prior; then the 12 prior rows; then the per-cell yield rows.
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
import bg_joint as J8


def blocks(res, recs, par):
    """Per-cell control chi2, window-block chi2, tail chi2, and the pieces after the cells."""
    cells = K.CELLS[res]
    theta, Lr, per = K.unpack(par, res)
    n_c = [r["dc"].size for r in recs]
    out = {"ctrl": {}, "ctrl_n": {}, "ctrl_pull": {}, "win": {}, "tail": {}}
    i = 0
    for k, c in enumerate(cells):
        rec, dat = recs[k], None
        N_m, N_c, k0, k1 = per[c]
        kv = k0 + k1 * rec["xc"]
        out["ctrl_n"][str(c)] = int(n_c[k])
        i += n_c[k] + 4 + 1
    return out, n_c


def main():
    for _r in ("Z", "J"):
        K.MEAN_FLOOR[_r] = K.MEAN_FLOOR_MEASURED[_r]
    rep = {}
    recs_all = K.layer_arrays()
    for res, fname in (("J", "data_fit_floor_J.json"), ("Z", "data_fit_floor_Z.json")):
        blob = json.load(open(os.path.join(HERE, fname), encoding="utf-8"))
        par = np.array(blob["par"], float)
        recs = recs_all[res]
        base, der, S = K.model(res)
        data = K.data_four(res)
        for c, r in zip(K.CELLS[res], recs):
            data[c]["dc"] = r["dc"]
        N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[res], recs)}
        C4 = K.whiteners(par, res, recs, data, base, der, S)
        theta, Lr, per = K.unpack(par, res)
        entry = {"chi2_sol": blob["chi2_sol"], "ndf": blob["ndf"], "cells": {}}
        tot = {"ctrl": 0.0, "win": 0.0, "tail": 0.0, "theta": 0.0, "yield": 0.0}
        quad = {}
        for k, c in enumerate(K.CELLS[res]):
            rec = recs[k]
            N_m, N_c, k0, k1 = per[c]
            kv = k0 + k1 * rec["xc"]
            sd = np.sqrt(np.maximum(data[c]["dc"], 1.0) + np.maximum(kv, 0.0) ** 2 * rec["sc"])
            r_ctrl = (data[c]["dc"] - (rec["fc"] * N_c + kv * rec["sc"])) / sd
            chi_ctrl = float(r_ctrl @ r_ctrl)
            # window block, whitened
            p = L.predict(rec, K.model_moments(theta, res, base, der, S)[0][c] * N_m,
                          K.model_moments(theta, res, base, der, S)[1][c],
                          K.model_moments(theta, res, base, der, S)[2][c],
                          K.model_moments(theta, res, base, der, S)[3][c], k0, k1, m_res=K.MRES[res])
            pred_w = (K.model_moments(theta, res, base, der, S)[0][c] * N_m
                      + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum()))
            d4 = np.array([data[c]["n_tot"] - pred_w, data[c]["mom"][0] - p["mean"],
                           data[c]["mom"][1] - p["var"], data[c]["mom"][2] - p["charge"]])
            w4 = np.linalg.solve(C4[k], d4)
            chi_win = float(w4 @ w4)
            sig = max(L.TAIL_SIGMA * N_m0[c], 1.0)
            chi_tail = float(((N_c - N_m) / sig) ** 2)
            tot["ctrl"] += chi_ctrl
            tot["win"] += chi_win
            tot["tail"] += chi_tail
            worst = np.argsort(-np.abs(r_ctrl))[:5]
            entry["cells_worst"] = entry.get("cells_worst", {})
            entry["cells_worst"][str(c)] = [{"x": float(rec["xc"][i]), "dc": float(data[c]["dc"][i]),
                                             "pred": float((rec["fc"] * N_c + kv * rec["sc"])[i]),
                                             "pull": float(r_ctrl[i]), "sw": float(rec["sc"][i])} for i in worst]
            entry["cells"][str(c)] = {"ctrl": chi_ctrl, "ctrl_ndf": int(rec["dc"].size), "win": chi_win,
                                      "tail": chi_tail, "k0": float(k0), "k1": float(k1),
                                      "N_m": float(N_m), "N_c": float(N_c),
                                      "max_abs_pull": float(np.max(np.abs(r_ctrl))),
                                      "n_pull_gt2": int((np.abs(r_ctrl) > 2).sum()),
                                      "slope_pull_vs_x": float(np.corrcoef(rec["xc"], r_ctrl)[0, 1]) if r_ctrl.size > 2 else 0.0}
            # k2 diagnostic: refit the control bins with (fc, sc, x sc, x^2 sc), signal tail fixed at the solution
            A = np.column_stack([rec["fc"], rec["sc"], rec["xc"] * rec["sc"], rec["xc"] ** 2 * rec["sc"]])
            W = 1.0 / np.maximum(sd, 1e-12)
            Aw = A * W[:, None]
            bw = data[c]["dc"] * W
            coef, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
            r_quad = (data[c]["dc"] - A @ coef) / sd
            quad[str(c)] = {"chi2_lin_from_solution": chi_ctrl, "chi2_quartic_free": float(r_quad @ r_quad),
                            "n_ctrl": int(rec["dc"].size), "k2_over_k0": float(coef[3] / (coef[1] + 1e-30))}
        entry["blocks"] = {kk: float(vv) for kk, vv in tot.items()}
        entry["k2_test"] = quad
        entry["k2_total"] = {"lin": float(sum(v["chi2_lin_from_solution"] for v in quad.values())),
                             "quad": float(sum(v["chi2_quartic_free"] for v in quad.values())),
                             "ndf": float(sum(v["n_ctrl"] for v in quad.values()) - 3 * len(quad))}
        rep[res] = entry
        print("== %s: chi2_sol %.2f ndf %d ratio %.3f" % (res, entry["chi2_sol"], entry["ndf"],
                                                          entry["chi2_sol"] / entry["ndf"]))
        print("   blocks", {k: round(v, 1) for k, v in entry["blocks"].items()})
        for c in K.CELLS[res]:
            e = entry["cells"][str(c)]
            print("   cell %2d ctrl %7.1f /%3d  win %6.2f  tail %5.2f  k0 %6.2f k1 %6.2f  maxpull %5.2f  |pull|>2 %2d  corr(x,pull) %+.2f"
                  % (c, e["ctrl"], e["ctrl_ndf"], e["win"], e["tail"], e["k0"], e["k1"], e["max_abs_pull"],
                     e["n_pull_gt2"], e["slope_pull_vs_x"]))
        for c in K.CELLS[res]:
            print("   worst bins cell %2d" % c, [("%+.2f" % w["x"], "%.0f/%.0f" % (w["dc"], w["pred"]),
                                                 "pull %+.1f" % w["pull"]) for w in entry["cells_worst"][str(c)][:3]])
        print("   k2 test: lin %.1f -> free quadratic %.1f over %d ctrl bins (%.1f saved, %d extra parameters)"
              % (entry["k2_total"]["lin"], entry["k2_total"]["quad"], int(entry["k2_total"]["ndf"]),
                 entry["k2_total"]["lin"] - entry["k2_total"]["quad"], len(K.CELLS[res])))
        print("   k2/k0 per cell", {c: "%.2f" % v["k2_over_k0"] for c, v in quad.items()}, flush=True)
    json.dump(rep, open(os.path.join(HERE, "kctrl.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kctrl.json")


if __name__ == "__main__":
    main()
