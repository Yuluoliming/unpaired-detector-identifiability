# -*- coding: utf-8 -*-
"""KA-L2: how much does the freeze point move the pull widths?  (Rerun of 2026-11-29 07:2x with the QR step;
the first run used the normal equations, which had not converged in Z.)

Three freeze points on the same K8 toy family: the data-driven start (a = 0, s = 1), the plain eight-iteration
point that bg_joint.py returns, and the injected truth (an oracle, to size the effect).  Each fit then runs to
convergence at its frozen whitening.

Known answer, written before the run: the three freeze points give pull widths that agree to 10% relative.
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))

import bg_joint as BJ
import fitlib as FL

T = int(os.environ.get("KA3_T", "20"))
OUT = os.environ.get("KA3_OUT", "ka3_freeze.json")
SEED = 20261203


def steps_of(truth, rs):
    st = [1e-5, 1e-5]
    for r, t in zip(rs, truth):
        N_mw = float(r["fw"].sum()) * t["N_m"]
        st += [max(N_mw * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
    return np.array(st)


def par0_of(truth, rs):
    p = [0.0, 1.0]
    for r, t in zip(rs, truth):
        p += [float(r["fw"].sum()) * t["N_m"], t["N_c"], t["k0"], t["k1"]]
    return np.array(p)


def main():
    rng = np.random.default_rng(SEED)
    recs_all = BJ.load()
    out = {"T": T, "seed": SEED, "known_answer": "freeze points agree to 10% in pull width", "cells": {}}
    for res in ("Z", "J"):
        rs = recs_all[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"],
                  "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        N_m0 = [r["fit"]["N_m"] for r in rs]
        spec = {"pars": ["a", "s"], "free_yield": True, "use_delta": False, "N_m0": N_m0,
                "m_res": BJ.MRES[res], "q2_m": BJ.Q2}
        backend = FL.MixtureBackend(res, rs, BJ.MRES[res], BJ.VM[res], BJ.QM, BJ.Q2)
        fit = FL.Fit(res, rs, data=[None] * len(rs), backend=backend, spec=spec)
        st = steps_of(truth, rs)
        p0 = par0_of(truth, rs)
        pT = np.array(p0, float)
        pT[0] = BJ.A_TRUE[res]
        pT[1] = BJ.S_TRUE[res]
        acc = {k: {"a": [], "s": [], "sa": [], "ss": []} for k in ("start", "plain8", "truth")}
        for _ in range(T):
            data = [BJ.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"],
                           BJ.A_TRUE[res], BJ.S_TRUE[res]) for r, t in zip(rs, truth)]
            fit.data = data
            r8 = fit.fit(p0, st, iters=8, refreeze="always")
            for tag, par_freeze in (("start", p0), ("plain8", np.array(r8["par"], float)), ("truth", pT)):
                f = fit.fit(p0, st, iters=60, refreeze="never", freeze_at=par_freeze)
                f = fit.fit(f["par"], st, iters=60, refreeze="never", freeze_at=par_freeze)
                acc[tag]["a"].append(float(f["par"][0]))
                acc[tag]["s"].append(float(f["par"][1]))
                acc[tag]["sa"].append(float(np.sqrt(max(f["cov"][0, 0], 0.0))))
                acc[tag]["ss"].append(float(np.sqrt(max(f["cov"][1, 1], 0.0))))
        rep = {}
        for tag in acc:
            A_ = np.array(acc[tag]["a"]); S_ = np.array(acc[tag]["s"])
            sa = np.array(acc[tag]["sa"]); ss = np.array(acc[tag]["ss"])
            rep[tag] = {"mean_a": float(A_.mean()), "sd_a": float(A_.std(ddof=1)),
                        "mean_s": float(S_.mean()), "sd_s": float(S_.std(ddof=1)),
                        "med_sig_a": float(np.median(sa)), "med_sig_s": float(np.median(ss)),
                        "pull_a_width": float(((A_ - BJ.A_TRUE[res]) / sa).std(ddof=1)),
                        "pull_s_width": float(((S_ - BJ.S_TRUE[res]) / ss).std(ddof=1))}
        out["cells"][res] = rep
        print(res, json.dumps({k: {kk: round(vv, 6) for kk, vv in v.items()} for k, v in rep.items()}))
    json.dump(out, open(os.path.join(HERE, OUT), "w"), indent=1)
    print("written", OUT)


main()
