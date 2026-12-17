# -*- coding: utf-8 -*-
"""How noisy is one model of the size of 6.2, and how noisy are the kit's 200 models?"""
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import driver as D
import g3fit3 as G3
import g3fit as G

D.setup()
pools_h, pools_d = D.pools()
PZ = pools_d["Z"]
pool = pools_h["Z"]
bm = [0, 4, 20]
st_r, st_m = [], []
t0 = time.time()
for r in range(24):
    m = G3.draw_pairs(pool, pool["n"], np.random.default_rng([555, r]))
    mod = __import__("g3fit3_gpu").make_model("Z", PZ, m, [555, r])
    s = __import__("g3fit3_gpu").model_sums(mod, None)
    st_r.append(G3.stats3("Z", s)[0])
    __import__("g3fit3_gpu").free(mod)
print("24 models in", round(time.time() - t0, 1), "s")
st_r = np.array(st_r)
vmm = D.vm_models()["Z"]
st_k = G3.stats3("Z", vmm)[0]
ref = D.references()["ref1"]
s0 = ref["sums0_Z"].sum(axis=(0, 1))
cov = G3.stats3("Z", s0)[1]
for b in bm:
    print("bin", b, "count per model %.0f" % (s0[b, 9] / 16),
          "std mean: mine %.3e kit %.3e  expect(cov/pairs) %.3e expect(cov/16pairs) %.3e" %
          (st_r[:, b, 0].std(ddof=1), st_k[:, b, 0].std(ddof=1),
           np.sqrt(cov[b, 0, 0] / ref["n_pairs_Z"]), np.sqrt(cov[b, 0, 0] / (ref["n_pairs_Z"] * 16))))
    print("      std var: mine %.3e kit %.3e" % (st_r[:, b, 1].std(ddof=1), st_k[:, b, 1].std(ddof=1)))
# the direction that matters: the variance of delta theta from 24 models
cfg = D.build("K")
J, C, prior, used = cfg["J"], cfg["C"], cfg["prior"], cfg["used"]
Pinv = np.diag(1.0 / prior ** 2)
Ci = np.linalg.inv(C)
F = J.T @ Ci @ J
A = 0.5 * (J.T @ Ci @ cfg["J2"] + cfg["J2"].T @ Ci @ J) + Pinv
Ai = np.linalg.inv(A)


def vm_of(S_r):
    dev = S_r - S_r.mean(axis=0)
    dth = dev @ (Ai @ J.T @ Ci).T
    return dth.T @ dth / (dth.shape[0] - 1.0)


S_mine = G.flat({res: G3.stats3(res, np.array([G3.model_sums for _ in []])) for res in []}, {}) if False else None
# statistics of my 24 models in the used bins
mine = G.flat({"Z": st_r}, {"Z": used["Z"]})
kitm = G.flat({"Z": st_k}, {"Z": used["Z"]})
V_m_mine, V_m_kit = vm_of(mine), vm_of(kitm)
Vstat = np.linalg.inv(A) @ F @ np.linalg.inv(A).T
print("sqrt(Vm/Vstat) per parameter, 24 own models:", np.round(np.sqrt(np.diag(V_m_mine) / np.diag(Vstat)), 2).tolist())
print("sqrt(Vm/Vstat) per parameter, kit's 200     :", np.round(np.sqrt(np.diag(V_m_kit) / np.diag(Vstat)), 2).tolist())

