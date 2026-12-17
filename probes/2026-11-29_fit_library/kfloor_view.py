# -*- coding: utf-8 -*-
"""What the mean-row floor does to the twelve parameters and to the rows' chi2.

Reads the solutions kfloor.py stored, re-applies the same floor to the whitening, and prints for the
floor-0 and the floored solution: the twelve parameters in units of their prior, their quoted sigma,
and the chi2 of each block of rows.  The chi2 of two floors is not a comparison (the metric changed),
so what is read here is where the chi2 sits in each solution and which parameters moved.

usage:  python -B kfloor_view.py J 0 1.5     /   python -B kfloor_view.py Z 0 1.0
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import kfit as K        # noqa: E402
import kfloor as F      # noqa: E402
import bg_like as L     # noqa: E402


def rescore(res, par, recs, data, base, der, S, N_m0):
    C4 = K.whiteners(par, res, recs, data, base, der, S)
    theta, Lr, per = K.unpack(par, res)
    fw, mean, var, chg, M = K.model_moments(theta, res, base, der, S)
    tot = {"ctrl": 0.0, "win": 0.0, "prior": 0.0, "count": 0.0, "mean": 0.0, "var": 0.0, "chg": 0.0,
           "theta": float(np.sum((theta / K.PRIOR) ** 2)),
           "delta": float(np.sum([((per[c][0] / (Lr * M[c]) - 1.0) / K.SIG_DELTA[res]) ** 2
                                  for c in K.CELLS[res]]))}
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
        for i, kk in enumerate(("count", "mean", "var", "chg")):
            tot[kk] += float(rw[i] ** 2)
    return tot


def main():
    res = sys.argv[1]
    floors = [float(x) for x in sys.argv[2:]] or [0.0, 1.5]
    recs_all = K.layer_arrays()
    recs = recs_all[res]
    base, der, S = K.model(res)
    data = K.data_four(res)
    for c, r in zip(K.CELLS[res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[res], recs)}
    sol = json.load(open(os.path.join(HERE, "kfloor_%s.json" % res), encoding="utf-8"))
    print("== %s: the twelve parameters, prior units, and where chi2 sits" % res)
    hdr = "  %-9s" % "parameter"
    rows = {}
    for fl in floors:
        par = np.array(sol["%.3f_sol" % fl]["par"], float)
        sg = np.array(sol["%.3f_sol" % fl]["sigma"], float)
        rows[fl] = (par, sg)
        hdr += "  floor %.2f (val,sigma)" % fl
    print(hdr)
    for i, n in enumerate(K.NAMES):
        line = "  %-9s" % n
        for fl in floors:
            par, sg = rows[fl]
            line += "   %+7.3f  %.3f" % (par[i] / K.PRIOR[i], sg[i] / K.PRIOR[i])
        print(line)
    print("  chi2 breakdown")
    print("  %-6s %8s %8s %8s %8s %8s %8s %8s %8s %8s"
          % ("floor", "total", "ctrl", "count", "mean", "var", "chg", "tail", "theta", "delta"))
    for fl in floors:
        F.FLOOR[0] = fl
        par, sg = rows[fl]
        t = rescore(res, par, recs, data, base, der, S, N_m0)
        tot = sum(t.values())
        print("  %-6.2f %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.2f %8.2f %8.2f"
              % (fl, tot, t["ctrl"], t["count"], t["mean"], t["var"], t["chg"], t["prior"],
                 t["theta"], t["delta"]))
    print("  (rows: %d control rows per cell, 4 window rows per cell, 1 tail row per cell)"
          % len(recs[0]["xc"]))


if __name__ == "__main__":
    main()
