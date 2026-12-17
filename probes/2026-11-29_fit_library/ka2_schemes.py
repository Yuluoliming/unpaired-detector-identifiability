# -*- coding: utf-8 -*-
"""KA-L1: two whitening schemes on the K8 toy family.

Run of 2026-11-29 17:20 PST with the QR step: the first run (this file's history in ka2_schemes.json) used the
normal equations, which do not converge in Z (s still moving at 40 iterations, chi2 still falling).  The header
below is the original text.

Known answer, written before the run: with the whitening frozen at the starting point and the fit run to
convergence, the pull widths of a and s are 0.90 to 1.10 in both resonances (the K8a/K8e lines).  The
refreeze-per-iteration scheme that bg_joint.py uses is run alongside for the contrast; it has no convergence
criterion that binds, so its result depends on the iteration cap (8 there).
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

T = int(os.environ.get("KAL1_T", "30"))
OUT = os.environ.get("KA2_OUT", "ka2_schemes.json")
SEED = 20261202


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
    out = {"T": T, "seed": SEED, "known_answer_written": "frozen-at-start, converged: pull widths 0.90 to 1.10",
           "cells": {}}
    for res in ("Z", "J"):
        rs = recs_all[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"],
                  "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        N_m0 = [r["fit"]["N_m"] for r in rs]
        spec = {"pars": ["a", "s"], "free_yield": True, "use_delta": False, "N_m0": N_m0,
                "m_res": BJ.MRES[res], "q2_m": BJ.Q2}
        backend = FL.MixtureBackend(res, rs, BJ.MRES[res], BJ.VM[res], BJ.QM, BJ.Q2)
        fit = FL.Fit(res, rs, data=[None] * len(rs), backend=backend, spec=spec)
        acc = {"frozen": {"a": [], "s": [], "sa": [], "ss": [], "chi2": []},
               "refr": {"a": [], "s": [], "sa": [], "ss": [], "chi2": []}}
        for _ in range(T):
            data = [BJ.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"],
                           BJ.A_TRUE[res], BJ.S_TRUE[res]) for r, t in zip(rs, truth)]
            fit.data = data
            p0 = par0_of(truth, rs)
            st = steps_of(truth, rs)
            for tag, refreeze in (("frozen", "never"), ("refr", "always")):
                stx = st if refreeze == "never" else st
                r1 = fit.fit(p0, stx, iters=(40 if refreeze == "never" else 8), refreeze=refreeze)
                acc[tag]["a"].append(float(r1["par"][0]))
                acc[tag]["s"].append(float(r1["par"][1]))
                acc[tag]["sa"].append(float(np.sqrt(max(r1["cov"][0, 0], 0.0))))
                acc[tag]["ss"].append(float(np.sqrt(max(r1["cov"][1, 1], 0.0))))
                acc[tag]["chi2"].append(float(r1["chi2"]))
        rep = {}
        for tag in ("frozen", "refr"):
            A_ = np.array(acc[tag]["a"]); S_ = np.array(acc[tag]["s"])
            sa = np.array(acc[tag]["sa"]); ss = np.array(acc[tag]["ss"]); ch = np.array(acc[tag]["chi2"])
            ndf = int(r1["ndf"])
            rep[tag] = {"mean_a": float(A_.mean()), "sd_a": float(A_.std(ddof=1)),
                        "mean_s": float(S_.mean()), "sd_s": float(S_.std(ddof=1)),
                        "med_sig_a": float(np.median(sa)), "med_sig_s": float(np.median(ss)),
                        "pull_a_mean": float(((A_ - BJ.A_TRUE[res]) / sa).mean()),
                        "pull_a_width": float(((A_ - BJ.A_TRUE[res]) / sa).std(ddof=1)),
                        "pull_s_mean": float(((S_ - BJ.S_TRUE[res]) / ss).mean()),
                        "pull_s_width": float(((S_ - BJ.S_TRUE[res]) / ss).std(ddof=1)),
                        "chi2_ndf": float(ch.mean() / ndf)}
        out["cells"][res] = rep
        print(res, json.dumps({k: {kk: round(vv, 5) for kk, vv in v.items()} for k, v in rep.items()}))
    out["step"] = "qr"
    json.dump(out, open(os.path.join(HERE, OUT), "w"), indent=1)
    print("written " + OUT)


main()