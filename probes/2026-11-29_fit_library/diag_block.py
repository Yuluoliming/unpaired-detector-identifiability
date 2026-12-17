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
par = np.array([0.0, 1.0] + [v for t in truth for v in (t["N_m"], t["N_c"], t["k0"], t["k1"])])
Cfix = BJ.whiteners(par, rs, res, data, "B", N_m0)
spec = {"pars": ["a", "s"], "free_yield": True, "use_delta": False, "N_m0": N_m0, "m_res": BJ.MRES[res], "q2_m": BJ.Q2}
backend = FL.MixtureBackend(res, rs, BJ.MRES[res], BJ.VM[res], BJ.QM, BJ.Q2)
fit = FL.Fit(res, rs, data, backend, spec)
mpar = np.array([0.0, 1.0] + [v for r, t in zip(rs, truth) for v in (float(r["fw"].sum()) * t["N_m"], t["N_c"], t["k0"], t["k1"])])
Cm = fit.whiteners(mpar)
k = 3
print("chol ref", np.diag(Cfix[k]) ** 2)
print("chol lib", np.diag(Cm[k]) ** 2)
theta = fit.theta(mpar); nw = fit.yields(mpar, theta); st = backend.stats(theta, nw)
rec = rs[k]; t = truth[k]; dat = data[k]
print("nw", nw[k], "fw*N_m", float(rec["fw"].sum()) * t["N_m"])
print("m_m v_m", st[k]["m_m"], st[k]["v_m"])
p = BJ.L.predict(rec, float(nw[k]), st[k]["m_m"], st[k]["v_m"], 0.0, t["k0"], t["k1"], m_res=BJ.MRES[res])
print("p", p)
print("mom", dat["mom"], "n_tot", dat["n_tot"])
Lh = Cm[k]
d4 = np.array([dat["n_tot"] - (nw[k] + t["k0"] * rec["sw"].sum() + t["k1"] * (rec["xw"] * rec["sw"]).sum()),
               dat["mom"][0] - p["mean"], dat["mom"][1] - p["var"], dat["mom"][2] - p["charge"]])
print("d4", d4)
print("lib block", np.linalg.solve(Lh, d4))
print("ref block", BJ.residuals(par, rs, res, data, "B", N_m0, Cfix)[k * 35 + 30:k * 35 + 34])
