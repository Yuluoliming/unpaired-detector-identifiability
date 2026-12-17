# -*- coding: utf-8 -*-
"""Does the resolution-scale bias depend on where the truth sits?  Z and J/psi at two truth values of s."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))
import bg_joint as BJ
import fitlib as FL

T = int(os.environ.get("KSHIFT_T", "60"))
SEED = 20261205
TRUTHS = {"Z": [1.00, 1.02, 1.05], "J": [1.00, 1.05]}


def steps_of(truth, rs):
    st = [1e-5, 1e-5]
    for r, t in zip(rs, truth):
        st += [max(float(r["fw"].sum()) * t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
    return np.array(st)


def par0_of(truth, rs):
    p = [0.0, 1.0]
    for r, t in zip(rs, truth):
        p += [float(r["fw"].sum()) * t["N_m"], t["N_c"], t["k0"], t["k1"]]
    return np.array(p)


def main():
    rng = np.random.default_rng(SEED)
    recs_all = BJ.load()
    out = {"T": T, "seed": SEED, "known_answer": "if the bias is a likelihood offset, it is the same at every truth",
           "cells": {}}
    for res in ("Z", "J"):
        rs = recs_all[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"],
                  "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        spec = {"pars": ["a", "s"], "free_yield": True, "use_delta": False,
                "N_m0": [r["fit"]["N_m"] for r in rs], "m_res": BJ.MRES[res], "q2_m": BJ.Q2}
        backend = FL.MixtureBackend(res, rs, BJ.MRES[res], BJ.VM[res], BJ.QM, BJ.Q2)
        fit = FL.Fit(res, rs, data=[None] * len(rs), backend=backend, spec=spec)
        p0 = par0_of(truth, rs)
        st = steps_of(truth, rs)
        out["cells"][res] = {}
        for strue in TRUTHS[res]:
            S, A = [], []
            for _ in range(T):
                data = [BJ.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"],
                               BJ.A_TRUE[res], strue) for r, t in zip(rs, truth)]
                fit.data = data
                f = fit.fit(p0, st, iters=40, tol=1e-9, refreeze="never")
                S.append(float(f["par"][1])); A.append(float(f["par"][0]))
            S = np.array(S); A = np.array(A)
            out["cells"][res]["%.3f" % strue] = {
                "s_true": strue, "T": T, "mean_s": float(S.mean()), "sd_s": float(S.std(ddof=1)),
                "bias_s": float(S.mean() - strue),
                "bias_rel": float((S.mean() - strue) / strue),
                "mean_a": float(A.mean()), "sd_a": float(A.std(ddof=1)),
                "bias_a": float(A.mean() - BJ.A_TRUE[res])}
            print(res, strue, json.dumps({k: round(v, 6) for k, v in out["cells"][res]["%.3f" % strue].items()}), flush=True)
    json.dump(out, open(os.path.join(HERE, "kshift.json"), "w"), indent=1)
    print("written kshift.json")


main()
