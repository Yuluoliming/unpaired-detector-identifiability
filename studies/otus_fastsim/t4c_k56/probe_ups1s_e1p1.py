# -*- coding: utf-8 -*-
"""Probe the pathological Upsilon(1S) e1p1 biased mass distribution."""
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE = os.path.join(ROOT, "work", "t4c_k56_work", "cache", "biased_ups1s_noFSR.npz")
NPZ = os.path.join(ROOT, "work", "priors", "biased_v1", "ups1s_nofsr_biased_v1_smoke.npz")
z = np.load(CACHE)
print("cache keys", sorted(z.files))
m = z["m_reco"]; ie = z["ieta"].astype(int); ip = z["ipt"].astype(int); w = z["w"]
sel = (ie == 1) & (ip == 1)
v = m[sel]; ww = w[sel]
print("n", v.size, "sumw", ww.sum(), "neff", ww.sum()**2/(ww**2).sum())
print("m min/max/mean/std", v.min(), v.max(), v.mean(), v.std())
print("percentiles", np.percentile(v, [0, 0.1, 1, 5, 16, 50, 84, 95, 99, 99.9, 100]))
print("window", np.sum((v >= 9.10) & (v <= 9.86)), "of", v.size)
h, e = np.histogram(v, bins=np.arange(9.10, 9.86 + 1e-9, 0.001), weights=ww)
idx = np.argsort(h)[-15:][::-1]
for i in idx:
    print("bin %.3f-%.3f  sumw=%.3f  n=%d" % (e[i], e[i+1], h[i], np.sum((v >= e[i]) & (v < e[i+1]))))
print("frac |m-9.4765|<0.005", np.mean(np.abs(v - 9.4765) < 0.005))
print("frac |m-9.46|<0.05", np.mean(np.abs(v - 9.46) < 0.05))
# raw mass from npz, same rows? cache preserves row order
z2 = np.load(NPZ)
mr = z2["m"]
print("raw m min/max/mean/std", mr[sel].min(), mr[sel].max(), mr[sel].mean(), mr[sel].std())
print("corr raw/reco", np.corrcoef(mr[sel], v)[0,1])
print("first 10 raw/reco", list(zip(mr[sel][:10], v[:10])))
