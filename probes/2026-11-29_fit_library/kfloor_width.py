# -*- coding: utf-8 -*-
import json, os, sys
os.environ.setdefault("KF_J_MODEL", "ktheta_v5_J_jpg2full_full.json")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import kfit as KF, kbase as KB
base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
x = np.array(base["par"], float)
ctx = {r: KB.setup(r) for r in KB.RES}
out = {}
for res in KB.RES:
    b = ctx[res]; th, Lr, per = KF.unpack(x[KF.SL[res]] if False else KB.block_par(x, res), res)
    fw, mean, var, chg, M = KF.model_moments(th, res, b["base"], b["der"], b["S"])
    rows = []
    for c, rec in zip(KF.CELLS[res], b["recs"]):
        N_m, N_c, k0, k1 = per[c]
        C4 = np.array(KF.L.window_cov(rec, fw[c]*N_m, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res], q2_m=KF.Q2), float)
        sd = float(np.sqrt(C4[1,1])); fl = float(KF.MEAN_FLOOR[res])
        rows.append({"cell": c, "sd_mean_MeV": sd*1e3, "floor_MeV": fl*1e3, "ratio": fl/sd})
    out[res] = {"floor_MeV": float(KF.MEAN_FLOOR[res])*1e3, "cells": rows}
    r = np.array([q["ratio"] for q in rows])
    print("%s floor %.2f MeV  statistical mean row %.3f to %.3f MeV  floor/sd %.1f to %.1f" %
          (res, out[res]["floor_MeV"], min(q["sd_mean_MeV"] for q in rows), max(q["sd_mean_MeV"] for q in rows), r.min(), r.max()))
json.dump(out, open(os.path.join(HERE, "kfloor_width.json"), "w", encoding="utf-8"), indent=1)
