"""Where the J/psi chi2 of the 12-parameter data fit comes from, block by block (2026-11-29).

The fit closes on Z at 1.09 but on J/psi at 1.89.  This splits the whitened residuals of the stored solution
into the control bands, the four-number window block, the tail prior, the parameter priors and the cell
normalisation priors, per cell, so the excess can be attributed instead of guessed at.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import kfit as K  # noqa: E402
import bg_like as L  # noqa: E402

for res in sys.argv[1:] or ["J"]:
    recs = K.layer_arrays()[res]
    base, der, S = K.model(res)
    data = K.data_four(res)
    for c, r in zip(K.CELLS[res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[res], recs)}
    path = os.path.join(HERE, "data_fit_%s.json" % res)
    d = json.load(open(path))
    par = np.array(d["par"])
    C4 = K.whiteners(par, res, recs, data, base, der, S)
    theta, Lr, per = K.unpack(par, res)
    fw, mean, var, chg, M = K.model_moments(theta, res, base, der, S)
    dump = {"res": res, "chi2": d["chi2_sol"], "ndf": d["ndf"], "cells": {}}
    tot = {"ctrl": 0.0, "win": 0.0, "prior": 0.0, "theta": float(np.sum((theta / K.PRIOR) ** 2)),
           "delta": float(np.sum([((per[c][0] / (Lr * M[c]) - 1.0) / K.SIG_DELTA[res]) ** 2
                                  for c in K.CELLS[res]]))}
    print("== %s: chi2 %.1f ndf %d" % (res, d["chi2_sol"], d["ndf"]))
    for k, c in enumerate(K.CELLS[res]):
        rec, dat = recs[k], data[c]
        N_m, N_c, k0, k1 = per[c]
        N_mw = fw[c] * N_m
        kv_c = k0 + k1 * rec["xc"]
        sdc = np.sqrt(np.maximum(dat["dc"], 1.0) + np.maximum(kv_c, 0.0) ** 2 * rec["sc"])
        rc = (dat["dc"] - (rec["fc"] * N_c + kv_c * rec["sc"])) / sdc
        p = L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=K.MRES[res])
        pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
        d4 = np.array([dat["n_tot"] - pred_w, dat["mom"][0] - p["mean"],
                       dat["mom"][1] - p["var"], dat["mom"][2] - p["charge"]])
        rw = np.linalg.solve(C4[k], d4)
        sig = max(L.TAIL_SIGMA * N_m0[c], 1.0)
        rp = (N_c - N_m) / sig
        tot["ctrl"] += float(rc @ rc)
        tot["win"] += float(rw @ rw)
        tot["prior"] += float(rp * rp)
        dump["cells"][str(c)] = {"ctrl": float(rc @ rc), "nctrl": int(rc.size), "win": float(rw @ rw),
                                 "prior": float(rp * rp), "pulls": rw.tolist()}
        print("  cell %-2d ctrl %7.1f (%4d rows)  win %7.1f  prior %5.2f" % (c, rc @ rc, rc.size, rw @ rw, rp * rp))
        print("           window pulls [count %6.2f  mean %6.2f  var %6.2f  charge %6.2f]" % tuple(rw))
    dump["totals"] = {k: float(v) for k, v in tot.items()}
    dump["par"] = par.tolist()
    dump["sigma"] = np.sqrt(np.maximum(np.diag(np.array(d["cov_sol"])), 1e-300)).tolist()
    json.dump(dump, open(os.path.join(HERE, "data_fit_blocks_%s.json" % res), "w"), indent=1)
    print("  totals:", {k: round(v, 1) for k, v in tot.items()},
          "sum", round(sum(tot.values()), 1))
