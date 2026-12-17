# -*- coding: utf-8 -*-
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))
sys.path.insert(0, HERE)
import bg_joint as BJ
import fitlib as FL
rng = np.random.default_rng(20261201)
recs_all = BJ.load(); res = "Z"; rs = recs_all[res]
truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"], "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
N_m0 = [r["fit"]["N_m"] for r in rs]
data = [BJ.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"], BJ.A_TRUE[res], BJ.S_TRUE[res]) for r, t in zip(rs, truth)]
spec = {"pars": ["a", "s"], "free_yield": True, "use_delta": False, "N_m0": N_m0, "m_res": BJ.MRES[res], "q2_m": BJ.Q2}
backend = FL.MixtureBackend(res, rs, BJ.MRES[res], BJ.VM[res], BJ.QM, BJ.Q2)
fit = FL.Fit(res, rs, data, backend, spec)
mpar = np.array([0.0, 1.0] + [v for r, t in zip(rs, truth) for v in (float(r["fw"].sum()) * t["N_m"], t["N_c"], t["k0"], t["k1"])])
theta = fit.theta(mpar); nw = fit.yields(mpar, theta); st = backend.stats(theta, nw)
k = 0; rec = rs[k]; t = truth[k]; dat = data[k]
print("theta", theta, "nw[0]", nw[0], "fw*N_m", float(rec["fw"].sum()) * t["N_m"])
p_ref = BJ.L.predict(rec, float(rec["fw"].sum()) * t["N_m"], BJ.MRES[res] + 0.0, BJ.VM[res], 0.0, t["k0"], t["k1"], m_res=BJ.MRES[res])
print("p_ref", p_ref)
print("p_lib", {kk: st[k][kk] for kk in ("n", "mean", "var", "charge", "B")})
print("k0,k1 truth", t["k0"], t["k1"])
print("par cell0", mpar[2:6])
