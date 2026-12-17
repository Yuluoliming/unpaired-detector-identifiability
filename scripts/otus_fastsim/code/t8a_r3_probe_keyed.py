# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from otus_fastsim.closure.keyed_rng import event_key, normals, uniforms

ids = np.arange(2008, dtype=np.int64)
key = event_key(ids)
a = normals(key, 3, "b0_mu1")
b = normals(key, 3, "b0_mu1")
perm = np.random.default_rng(1).permutation(ids.size)
c = normals(key[perm], 3, "b0_mu1")
print("deterministic:", np.array_equal(a, b))
print("permutation invariant:", np.array_equal(a[perm], c))
d = normals(key, 4, "b0_mu1")
print("rep independence corr:", round(float(np.corrcoef(a[:, 0], d[:, 0])[0, 1]), 4))
e = normals(key, 3, "b0_mu2")
print("purpose corr:", round(float(np.corrcoef(a[:, 0], e[:, 0])[0, 1]), 4))
x = a.ravel()
print("n", x.size, "mean", round(float(x.mean()), 4), "var", round(float(x.var()), 4),
      "max|z|", round(float(np.abs(x).max()), 3))
# marginal KS vs normal
from scipy import stats
print("KS p:", round(float(stats.kstest(x, "norm").pvalue), 3))
# uniformity
u = uniforms(key, 3, "kernel", 1)[:, 0]
print("uniform KS p:", round(float(stats.kstest(u, "uniform").pvalue), 3))
