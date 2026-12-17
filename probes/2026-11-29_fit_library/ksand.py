# -*- coding: utf-8 -*-
"""Is the Z resolution scale's quoted error wide because the whitening is frozen at the start?

The toy says sd_s = 1.4737e-3 while the quoted sigma is 2.3331e-3 (KA-L1, T=200).  Two candidates:
the metric is evaluated at (a,s) = (0,1) while the data are generated at (0.002,1.02), and the estimator's
variance under a mismatched metric is the sandwich, not the inverse.  Both are computed analytically here --
no toys.  Known answer, written before the run: the sandwich at the truth reproduces the toys' scatter to
within 10 per cent, and the quoted inverse at the start is the wide one.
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
import fitlib as FL

LA1_SD = {"Z": 1.4737356956575907e-03, "J": 2.7308467180422913e-03}   # KA-L1 frozen scheme
LA1_SIG = {"Z": 2.3331102358149234e-03, "J": 2.9329944466632823e-03}


def steps_of(truth, rs):
    st = [1e-5, 1e-5]
    for r, t in zip(rs, truth):
        N_mw = float(r["fw"].sum()) * t["N_m"]
        st += [max(N_mw * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
    return np.array(st)


def par_of(truth, rs, a, s):
    p = [a, s]
    for r, t in zip(rs, truth):
        p += [float(r["fw"].sum()) * t["N_m"], t["N_c"], t["k0"], t["k1"]]
    return np.array(p)


def cov_blocks(fit, par):
    """The 4x4 window covariances at par, one per cell (not the Cholesky)."""
    theta = fit.theta(par)
    cl = fit.cells(par)
    nw = np.array([c[0] for c in cl])
    kk = [(c[2], c[3]) for c in cl]
    st = fit.backend.stats(theta, nw, kk)
    out = []
    for k, rec in enumerate(fit.recs):
        p = st[k]
        out.append(np.array(L.window_cov(rec, float(nw[k]), p["m_m"], p["v_m"],
                                         p.get("q_m", fit.q_mean), kk[k][0], kk[k][1],
                                         m_res=fit.m_res, q2_m=fit.q2_m), float))
    return out


def sandwich(fit, par, steps, Lfix, Ctrue):
    J, r0 = fit._jac(par, steps, Lfix, False)
    A = J.T @ J
    Ainv = np.linalg.inv(A)
    # W: identity everywhere except the four-number blocks, where it is Lfix^-1 Ctrue Lfix^-T
    W = np.eye(J.shape[0])
    nctrl = [rec["xc"].size for rec in fit.recs]
    i = 0
    for k, rec in enumerate(fit.recs):
        i += nctrl[k]
        Lk = Lfix[k]
        Wk = np.linalg.solve(Lk, np.linalg.solve(Lk, Ctrue[k]).T)
        W[i:i + 4, i:i + 4] = Wk
        i += 4 + 1                     # four numbers + the tail prior row
    cov = Ainv @ (J.T @ W @ J) @ Ainv
    return J, Ainv, cov


def data_at(fit, par):
    """The four numbers and the control bins at the model's own prediction for par (no noise)."""
    theta = fit.theta(par)
    cl = fit.cells(par)
    nw = np.array([c[0] for c in cl])
    kk = [(c[2], c[3]) for c in cl]
    st = fit.backend.stats(theta, nw, kk)
    out = []
    for k, rec in enumerate(fit.recs):
        N_mw, N_c, k0, k1 = cl[k]
        p = st[k]
        kv = k0 + k1 * rec["xc"]
        p4 = L.predict(rec, float(N_mw), p["m_m"], p["v_m"], p.get("q_m", fit.q_mean), k0, k1,
                       m_res=fit.m_res)
        out.append({"dc": np.clip(rec["fc"] * N_c + kv * rec["sc"], 0.0, None),
                    "n_tot": float(N_mw + k0 * rec["sw"].sum() + k1 * (rec["xw"] * rec["sw"]).sum()),
                    "mom": np.array([p4["mean"], p4["var"], p4["charge"]])})
    return out


def main():
    recs_all = BJ.load()
    out = {"known_answer": "sandwich at the truth reproduces KA-L1's scatter to 10 per cent", "cells": {}}
    for res in ("Z", "J"):
        rs = recs_all[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"],
                  "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        spec = {"pars": ["a", "s"], "free_yield": True, "use_delta": False,
                "N_m0": [r["fit"]["N_m"] for r in rs], "m_res": BJ.MRES[res], "q2_m": BJ.Q2}
        backend = FL.MixtureBackend(res, rs, BJ.MRES[res], BJ.VM[res], BJ.QM, BJ.Q2)
        fit = FL.Fit(res, rs, data=[None] * len(rs), backend=backend, spec=spec)
        p0 = par_of(truth, rs, 0.0, 1.0)
        pt = par_of(truth, rs, BJ.A_TRUE[res], BJ.S_TRUE[res])
        steps = steps_of(truth, rs)
        fit.data = data_at(fit, pt)
        L0 = fit.whiteners(p0)
        Lt = fit.whiteners(pt)
        C0 = cov_blocks(fit, p0)
        Ct = cov_blocks(fit, pt)
        rep = {}
        for tag, Lfix, dname in (("metric_at_start", L0, "start"), ("metric_at_truth", Lt, "truth")):
            for ctag, Ctrue in (("true_cov_start", C0), ("true_cov_truth", Ct)):
                J, Ainv, cov = sandwich(fit, pt, steps, Lfix, Ctrue)
                rep[tag + "/" + ctag] = {
                    "sigma_s_quoted": float(np.sqrt(max(Ainv[1, 1], 0.0))),
                    "sigma_s_sandwich": float(np.sqrt(max(cov[1, 1], 0.0))),
                    "sigma_a_quoted": float(np.sqrt(max(Ainv[0, 0], 0.0))),
                    "sigma_a_sandwich": float(np.sqrt(max(cov[0, 0], 0.0)))}
        rep["toys"] = {"sd_s": LA1_SD[res], "med_sigma_s": LA1_SIG[res]}
        out["cells"][res] = rep
        print(res)
        for k in rep:
            if k == "toys":
                print("  %-32s sd_s %.4e  sigma_s %.4e  ratio %.3f" %
                      ("toys (KA-L1)", rep[k]["sd_s"], rep[k]["med_sigma_s"],
                       rep[k]["sd_s"] / rep[k]["med_sigma_s"]))
                continue
            v = rep[k]
            print("  %-32s quoted s %.4e  sandwich s %.4e | quoted a %.3e sandwich a %.3e" %
                  (k, v["sigma_s_quoted"], v["sigma_s_sandwich"], v["sigma_a_quoted"], v["sigma_a_sandwich"]))
    json.dump(out, open(os.path.join(HERE, "ksand.json"), "w"), indent=1)
    print("written ksand.json")


main()