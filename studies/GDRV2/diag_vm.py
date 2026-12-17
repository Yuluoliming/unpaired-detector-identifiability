# -*- coding: utf-8 -*-
"""Diagnostic: the size of V_m against V_stat per parameter, and the noise of the kit's 200 models."""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import driver as D
import g3fit3 as G3
import g3fit as G

D.setup()
cfg = D.build("K")
alg = cfg["alg"]
vs, vm = np.diag(alg["V_stat"]), np.diag(alg["V_m"])
vt = np.diag(alg["V_tot"])
for i, n in enumerate(D.NAMES):
    print("%-9s sqrt(Vm/Vtot) %.3f  sqrt(Vstat/Vtot) %.3f  err %.3e prior %.3e rho %.3f" %
          (n, np.sqrt(vm[i] / vt[i]), np.sqrt(vs[i] / vt[i]), np.sqrt(vt[i]), D.PRIOR[i],
           alg["delivered"][i] / D.PRIOR[i]))

# noise of the kit's models against the expected one
vmZ = D.vm_models()["Z"]
st = G3.stats3("Z", vmZ)[0]              # (200, 288, 3)
ref = D.references()["ref1"]
s0 = ref["sums0_Z"].sum(axis=(0, 1))
cov = G3.stats3("Z", s0)[1]
n_model = float(ref["n_pairs_Z"]) * float(ref["n_rep_Z"])
b = 4
print("bin", b, "std over models of mean mass %.4e expected %.4e" %
      (st[:, b, 0].std(ddof=1), np.sqrt(cov[b, 0, 0] / n_model)))
print("bin", b, "std over models of variance %.4e expected %.4e" %
      (st[:, b, 1].std(ddof=1), np.sqrt(cov[b, 1, 1] / n_model)))
print("mean stat", st[:, b, 0].mean(), "ref", G3.stats3("Z", s0)[0][b, 0])
