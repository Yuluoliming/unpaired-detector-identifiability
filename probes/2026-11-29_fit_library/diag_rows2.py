# -*- coding: utf-8 -*-
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))
sys.path.insert(0, HERE)
import bg_joint as BJ
import fitlib as FL

rng = np.random.default_rng(20261201)
recs_all = BJ.load()
res = "Z"
rs = recs_all[res]
truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"], "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
N_m0 = [r["fit"]["N_m"] for r in rs]
data = [BJ.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"], BJ.A_TRUE[res], BJ.S_TRUE[res]) for r, t in zip(rs, truth)]

par = [0.0, 1.0]
for t in truth:
    par += [t["N_m"], t["N_c"], t["k0"], t["k1"]]
par = np.array(par)
Cfix = BJ.whiteners(par, rs, res, data, "B", N_m0)
r_ref = BJ.residuals(par, rs, res, data, "B", N_m0, Cfix)

spec = {"pars": ["a", "s"], "free_yield": True, "use_delta": False, "N_m0": N_m0, "m_res": BJ.MRES[res], "q2_m": BJ.Q2}
backend = FL.MixtureBackend(res, rs, BJ.MRES[res], BJ.VM[res], BJ.QM, BJ.Q2)
fit = FL.Fit(res, rs, data, backend, spec)
mpar = [0.0, 1.0]
for r, t in zip(rs, truth):
    mpar += [float(r["fw"].sum()) * t["N_m"], t["N_c"], t["k0"], t["k1"]]
mpar = np.array(mpar)
Cfix_m = fit.whiteners(mpar)
r_lib = fit.residuals(mpar, Cfix_m)
print("sizes", r_ref.size, r_lib.size)
print("max abs ref", np.abs(r_ref).max(), "lib", np.abs(r_lib).max())
n = min(r_ref.size, r_lib.size)
d = np.abs(r_ref[:n] - r_lib[:n])
print("max diff", d.max(), "argmax", d.argmax())
i = int(d.argmax())
print("ref", r_ref[max(0,i-2):i+3])
print("lib", r_lib[max(0,i-2):i+3])
# per-cell block: compare the first cell's rows
print("cell0 rows ref", r_ref[:6])
print("cell0 rows lib", r_lib[:6])
print("--- per cell")
for k in range(5):
    sl = slice(k * 35, k * 35 + 35)
    dd = np.abs(r_ref[sl] - r_lib[sl])
    print("cell", k, "Z", rs[k]["cell"], "maxdiff", float(dd.max()), "at", int(dd.argmax()))
k = 3
rec = rs[k]; t = truth[k]; dat = data[k]
N_mw = float(rec["fw"].sum()) * t["N_m"]
kN = t["k0"]; k1 = t["k1"]
C_ref = BJ.L.window_cov(rec, N_mw, BJ.MRES[res] + 0.0, BJ.VM[res] * 1.0, BJ.QM, kN, k1, m_res=BJ.MRES[res], q2_m=BJ.Q2)
st = backend.stats({"a": 0.0, "s": 1.0}, np.array([float(r["fw"].sum()) * tt["N_m"] for r, tt in zip(rs, truth)]))
C_lib = BJ.L.window_cov(rec, N_mw, st[k]["mean"], st[k]["var"], 0.0, kN, k1, m_res=BJ.MRES[res], q2_m=BJ.Q2)
print("C4 ref diag", np.diag(C_ref))
print("C4 lib diag", np.diag(C_lib))
print("st[k]", st[k])
print("pred", BJ.L.predict(rec, N_mw, BJ.MRES[res], BJ.VM[res], BJ.QM, kN, k1, m_res=BJ.MRES[res]))
