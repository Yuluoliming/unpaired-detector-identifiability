# -*- coding: utf-8 -*-
"""Self-consistency: draw the four numbers from the fit's own prediction at the truth, then fit.
   If s comes back biased here, the offset kshift.py measured is in the estimator, not in the generator."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))
import bg_joint as BJ
import bg_like as L
import fitlib as FL

T = int(os.environ.get("KBIAS2_T", "100"))
SEED = 20261207


def main():
    rng = np.random.default_rng(SEED)
    recs_all = BJ.load()
    out = {"T": T, "seed": SEED, "question": "is the fit's own prediction an unbiased fixed point of the fit?",
           "cells": {}}
    for res in ("Z", "J"):
        rs = recs_all[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"],
                  "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        spec = {"pars": ["a", "s"], "free_yield": True, "use_delta": False,
                "N_m0": [r["fit"]["N_m"] for r in rs], "m_res": BJ.MRES[res], "q2_m": BJ.Q2}
        backend = FL.MixtureBackend(res, rs, BJ.MRES[res], BJ.VM[res], BJ.QM, BJ.Q2)
        fit = FL.Fit(res, rs, data=[None] * len(rs), backend=backend, spec=spec)
        th = {"a": BJ.A_TRUE[res], "s": BJ.S_TRUE[res]}
        nw = np.array([float(r["fw"].sum()) * t["N_m"] for r, t in zip(rs, truth)])
        kk = [(t["k0"], t["k1"]) for t in truth]
        pred = backend.stats(th, nw, kk)
        Ch = []
        for k, (rec, p) in enumerate(zip(rs, pred)):
            C = L.window_cov(rec, float(nw[k]), p["m_m"], p["v_m"], p["q_m"], kk[k][0], kk[k][1],
                             m_res=BJ.MRES[res], q2_m=BJ.Q2)
            Ch.append(BJ._safe_chol(np.array(C, float)))
        p0 = np.array([0.0, 1.0] + sum([[nw[k], truth[k]["N_c"], truth[k]["k0"], truth[k]["k1"]]
                                        for k in range(len(rs))], []), float)
        st = np.array([1e-5, 1e-5] + sum([[max(nw[k] * 1e-4, 1e-3), max(truth[k]["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
                                          for k in range(len(rs))], []), float)
        S, A = [], []
        for _ in range(T):
            data = []
            for k, (rec, p) in enumerate(zip(rs, pred)):
                z = rng.normal(size=4)
                four = np.array([p["n"], p["mean"], p["var"], p["charge"]], float) + Ch[k] @ z
                kv_c = kk[k][0] + kk[k][1] * rec["xc"]
                dc = rng.poisson(np.clip(rec["fc"] * truth[k]["N_c"] + kv_c * rec["sc"], 0, None)).astype(float)
                data.append({"dc": dc, "n_tot": float(four[0]), "mom": four[1:], "m4e": None})
            fit.data = data
            f = fit.fit(p0, st, iters=40, tol=1e-9, refreeze="never")
            S.append(float(f["par"][1])); A.append(float(f["par"][0]))
        S = np.array(S); A = np.array(A)
        out["cells"][res] = {"s_true": BJ.S_TRUE[res], "a_true": BJ.A_TRUE[res], "T": T,
                             "mean_s": float(S.mean()), "sd_s": float(S.std(ddof=1)),
                             "bias_s": float(S.mean() - BJ.S_TRUE[res]),
                             "bias_rel": float((S.mean() - BJ.S_TRUE[res]) / BJ.S_TRUE[res]),
                             "mean_a": float(A.mean()), "sd_a": float(A.std(ddof=1)),
                             "bias_a": float(A.mean() - BJ.A_TRUE[res])}
        print(res, json.dumps({k: round(v, 7) for k, v in out["cells"][res].items()}), flush=True)
    json.dump(out, open(os.path.join(HERE, "kbias2.json"), "w"), indent=1)
    print("written kbias2.json")


main()
