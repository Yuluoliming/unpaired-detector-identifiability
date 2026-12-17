# -*- coding: utf-8 -*-
"""Build the test points for BGREV2 and this side's reference numbers for them.

The points are the layer's own fits at their fitted (N_m, N_c, k0, k1), plus a perturbed twin, with the
model's m_m, v_m, q_m and the masses in the absolute frame (m_res passed everywhere).
Outputs:
  task_book/BGREV2_payload/test_points.json    the payload's points (no answers in it)
  probes/2026-11-29_background_layer/bgrev2_reference.json   this side's numbers for the comparison
"""
import json
import os
import numpy as np

import bg_like as L

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PAYLOAD = os.path.join(ROOT, "task_book", "BGREV2_payload")
MRES = {"Z": 91.1876, "J": 3.0969}
VM = {"Z": 2.56, "J": 9.0e-4}
CELLS = {"Z": [4, 8, 9, 13, 14, 19], "J": [2, 3, 7, 8, 12, 13, 17, 18]}
ARR = np.load(os.path.join(HERE, "bg_fitlayer_arrays.npz"))
FIT = json.load(open(os.path.join(HERE, "bg_fitlayer.json")))


def rec(res, cell):
    d = {}
    for k in ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw", "s0", "mu_b", "v_b", "var_mu", "var_v",
              "cov_muv", "q_b", "Vq", "q_cov", "q_beta", "sd2", "cov_k_cond", "cov_u", "B"):
        d[k] = np.asarray(ARR["%s_%d_%s" % (res, cell, k)])
    return d


def fitline(res, cell):
    return FIT[res][str(cell)]["fit"]


out_points = []
ref = {"points": []}
for res in ("Z", "J"):
    for cell in CELLS[res]:
        r = rec(res, cell)
        f = fitline(res, cell)
        u = np.array([f["N_m"], f["N_c"], f["k0"], f["k1"]], float)   # (N_m full range, N_c, k0, k1)
        fwsum = float(r["fw"].sum())
        N_mw = fwsum * u[0]
        N_c = u[1]
        base = dict(res=res, cell=cell, N_m0=float(u[0]), m_res=MRES[res], N_c=float(N_c),
                    k0=float(u[2]), k1=float(u[3]))
        variants = [
            ("a", dict(N_m=float(N_mw), m_m=float(MRES[res] + 0.02), v_m=VM[res], q_m=0.0,
                       k0=float(u[2]), k1=float(u[3]), N_c=float(N_c), m4e=float(3.0 * VM[res] ** 2), q2=0.01)),
            ("b", dict(N_m=float(0.6 * N_mw), m_m=float(MRES[res] + 0.05), v_m=float(1.5 * VM[res]), q_m=0.05,
                       k0=float(1.1 * u[2]), k1=float(0.9 * u[3]), N_c=float(1.05 * N_c),
                       m4e=float(2.0 * VM[res] ** 2), q2=0.02)),
        ]
        for tag, v in variants:
            pt = dict(base)
            pt.update(v)
            pt["tag"] = tag
            if not np.isfinite(L.predict(r, v["N_m"], v["m_m"], v["v_m"], v["q_m"], v["k0"], v["k1"],
                                         m_res=MRES[res])["mean"]):
                print("skip", res, cell, tag)
                continue
            out_points.append(pt)
            p = L.predict(r, v["N_m"], v["m_m"], v["v_m"], v["q_m"], v["k0"], v["k1"], m_res=MRES[res])
            # the point's q2 is the signal's charge second moment (ERRATA_2, E4); the Gaussian default
            # 2 q_m^2 is only for a point that does not give one
            m4, q2 = L.mixture_moments(r, v["N_m"], v["m_m"], v["v_m"], v["q_m"], v["k0"], v["k1"],
                                       m_res=MRES[res], q2_m=float(v["q2"]))
            rows = L.rows(r, base["N_m0"])
            ctrl, win, prior = L.row_prediction(r, v["N_m"], v["N_c"], v["k0"], v["k1"], base["N_m0"])
            ref["points"].append(dict(
                res=res, cell=cell, tag=tag,
                four=[p["n"], p["mean"], p["var"], p["charge"]], B=p["B"], m4=m4, q2=q2,
                poisson_cov=L.poisson_cov(p, v["m4e"], v["q2"]).tolist(),
                cov_bmqv=L.cov_bmqv(r, v["k0"], v["k1"], r["cov_k_cond"], m_res=MRES[res]).tolist(),
                cov_moments=L.cov_moments(r, v["N_m"], v["m_m"], v["v_m"], v["q_m"], v["k0"], v["k1"],
                                          m_res=MRES[res]).tolist(),
                syst_cov=L.syst_cov(r, v["N_m"], v["m_m"], v["v_m"], v["q_m"], v["k0"], v["k1"],
                                    r["cov_k_cond"], m_res=MRES[res]).tolist(),
                window_cov=L.window_cov(r, v["N_m"], v["m_m"], v["v_m"], v["q_m"], v["k0"], v["k1"],
                                        m_res=MRES[res], q2_m=float(v["q2"])).tolist(),
                rows_pred=[list(map(float, ctrl)), float(win), float(prior)],
                rows_shape=dict(n_ctrl=int(len(rows["dc"])), dw=float(rows["dw"]), fw=float(rows["fw"]),
                                s0=float(rows["s0"]), s1=float(rows["s1"])),
            ))

os.makedirs(PAYLOAD, exist_ok=True)
with open(os.path.join(PAYLOAD, "test_points.json"), "w") as fh:
    json.dump({"note": "the points at which the four numbers and their covariances are to be produced",
               "cells": CELLS, "masses": MRES, "points": out_points}, fh, indent=1)
with open(os.path.join(HERE, "bgrev2_reference.json"), "w") as fh:
    json.dump(ref, fh, indent=1)
print("points", len(out_points))
print("payload", os.path.join(PAYLOAD, "test_points.json"))
