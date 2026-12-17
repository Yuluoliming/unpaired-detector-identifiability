
# -*- coding: utf-8 -*-
import sys, numpy as np
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\src")
from otus_fastsim.truth.rebuild import rebuild_at_mass_4vec, kin_from_muons
M1, M2, MMU = 9.4603, 10.02326, 0.1056583755
rng = np.random.default_rng(7)
n = 2000
pt1 = rng.uniform(3.5, 20, n); eta1 = rng.uniform(-2.4, 2.4, n); phi1 = rng.uniform(-np.pi, np.pi, n)
pt2 = rng.uniform(3.5, 20, n); eta2 = rng.uniform(-2.4, 2.4, n); phi2 = rng.uniform(-np.pi, np.pi, n)
a = rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, M2)
f = M2 / M1
b = rebuild_at_mass_4vec(pt1 * f, eta1, phi1, pt2 * f, eta2, phi2, M2)
for i in (0, 1):
    for k in ("px", "py", "pz", "e"):
        rel = np.abs(a[i][k] - b[i][k]) / max(1e-12, np.abs(a[i][k]).max())
        print(i, k, "max rel", float(np.max(rel)))
ka = kin_from_muons(a[0]); kb = kin_from_muons(b[0])
print("pt rel", float(np.max(np.abs(ka["pt"] - kb["pt"]) / ka["pt"])))
print("eta abs", float(np.max(np.abs(ka["eta"] - kb["eta"]))))
