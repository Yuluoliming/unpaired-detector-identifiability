# -*- coding: utf-8 -*-
"""At the truth: are the window's count, mean, variance and charge pulling as their covariance says?"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B
import bg_like as L

def main():
    rng = np.random.default_rng(20261132)
    recs = B.load()
    T = 50
    for res in ("J", "Z"):
        rs = recs[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"], "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        z = {k: [[] for _ in rs] for k in ("count", "mean", "var", "charge")}
        for _ in range(T):
            data = [B.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"], B.A_TRUE[res], B.S_TRUE[res])
                    for r, t in zip(rs, truth)]
            for ic, (r, t, dat) in enumerate(zip(rs, truth, data)):
                N_mw = float(r["fw"].sum()) * t["N_m"]
                m_m = B.MM[res] + B.A_TRUE[res]
                v_m = B.VM[res] * B.S_TRUE[res] ** 2
                p = L.predict(r, N_mw, m_m, v_m, B.QM, t["k0"], t["k1"], m_res=B.MM[res])
                m4e, q2 = L.mixture_moments(r, N_mw, m_m, v_m, B.QM, t["k0"], t["k1"], m_res=B.MM[res], q2_m=B.Q2)
                C = L.poisson_cov(p, m4e, q2)
                C[0, 0] += float(np.clip(t["k0"] + t["k1"] * r["xw"], 0, None) ** 2 @ r["sw"])
                C[1:, 1:] += L.cov_moments(r, N_mw, m_m, v_m, B.QM, t["k0"], t["k1"], m_res=B.MM[res])
                d = np.array([dat["n_tot"], dat["mom"][0], dat["mom"][1], dat["mom"][2]]) - np.array([p["n"], p["mean"], p["var"], p["charge"]])
                C = C + np.eye(4) * 1e-30
                zz = d / np.sqrt(np.diag(C))
                for k, v in zip(("count", "mean", "var", "charge"), zz):
                    z[k][ic].append(v)
        print("== %s  (%d toys)" % (res, T))
        for k in ("count", "mean", "var", "charge"):
            A_ = np.array(z[k])
            print("  %-6s per cell sd %s" % (k, np.round(A_.std(axis=1, ddof=1), 3)))
            print("         per cell mean %s" % np.round(A_.mean(axis=1), 2))
main()
