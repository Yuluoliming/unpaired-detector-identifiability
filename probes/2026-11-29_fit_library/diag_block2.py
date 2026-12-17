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
Cm = fit.whiteners(mpar)
r_lib = fit.residuals(mpar, Cm)
k = 3
print("Cfix diag in residuals path", np.diag(Cm[k]) ** 2)
print("r_lib 135..139", r_lib[k * 35 + 30:k * 35 + 35])
par = np.array([0.0, 1.0] + [v for t in truth for v in (t["N_m"], t["N_c"], t["k0"], t["k1"])])
Cfix_ref = BJ.whiteners(par, rs, res, data, "B", N_m0)
print("ref Cfix diag", np.diag(Cfix_ref[k]) ** 2)
print("r_ref 135..139", BJ.residuals(par, rs, res, data, "B", N_m0, Cfix_ref)[k * 35 + 30:k * 35 + 35])
