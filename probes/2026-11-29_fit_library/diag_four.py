# -*- coding: utf-8 -*-
"""Where the Z bias sits: at the injected truth, the four window numbers against predict(), one cell at a time.

T toys, no fit.  Per cell and per number: mean(data - predict) in units of its own predicted sigma (a pull mean)
and the RMS of that pull.  A biased variance row is what a biased s would follow from.
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))

import bg_joint as BJ
import bg_like as L

T = int(os.environ.get("DV_T", "400"))
SEED = 20261204
NAMES = ("count", "mean", "var", "charge")


def main():
    rng = np.random.default_rng(SEED)
    recs_all = BJ.load()
    out = {"T": T, "seed": SEED, "cells": {}}
    for res in ("Z", "J"):
        rs = recs_all[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"],
                  "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        pulls = {str(c): np.zeros((T, 4)) for c in range(len(rs))}
        mdiff = {str(c): np.zeros((T, 4)) for c in range(len(rs))}
        for it in range(T):
            for c, (r, t) in enumerate(zip(rs, truth)):
                g = BJ.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"],
                           BJ.A_TRUE[res], BJ.S_TRUE[res])
                N_mw = float(r["fw"].sum()) * t["N_m"]
                mm = BJ.MRES[res] + BJ.A_TRUE[res]
                vv = BJ.VM[res] * BJ.S_TRUE[res] ** 2
                p = L.predict(r, N_mw, mm, vv, BJ.QM, t["k0"], t["k1"], m_res=BJ.MRES[res])
                C = L.window_cov(r, N_mw, mm, vv, BJ.QM, t["k0"], t["k1"],
                                 m_res=BJ.MRES[res], q2_m=BJ.Q2)
                dat = np.array([g["n_tot"], g["mom"][0], g["mom"][1], g["mom"][2]])
                pred = np.array([p["n"], p["mean"], p["var"], p["charge"]])
                sd = np.sqrt(np.maximum(np.diag(C), 1e-300))
                pulls[str(c)][it] = (dat - pred) / sd
                mdiff[str(c)][it] = dat - pred
        rep = {}
        for c in range(len(rs)):
            pr = pulls[str(c)]
            rep[str(c)] = {"pull_mean": np.round(pr.mean(axis=0), 4).tolist(),
                           "pull_rms": np.round(pr.std(axis=0, ddof=1), 4).tolist(),
                           "diff_mean": np.round(mdiff[str(c)].mean(axis=0), 8).tolist()}
        out["cells"][res] = rep
        print(res, json.dumps(rep))
    json.dump(out, open(os.path.join(HERE, "diag_four.json"), "w"), indent=1)
    print("written diag_four.json")


main()
