import time, numpy as np
from lib import *
t0 = time.time()
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV20"
g = np.load(OUT + r"\groups.npz")
G = {k: g[k] for k in ["B", "xg", "ilo", "ihi", "ipt", "iy"]}
h = np.load(OUT + r"\datahist.npz")
d_lo, d_hi, d_pt, v_pt = h["d_lo"], h["d_hi"], h["d_pt"], h["v_pt"]
print("d_lo", np.round(d_lo, 1)); print("d_hi", np.round(d_hi, 1))
print("valid bins per |y|:", (d_pt > 300).sum(axis=1))
par, e1, e2, passes, change, f1, f2, valid = fit_spectrum(G, d_lo, d_hi, d_pt, v_pt, verbose=True)
print("passes", passes, "final change", change)
print("free e1:", int(f1.sum()), np.nonzero(f1)[0].tolist(), " free e2:", int(f2.sum()), np.nonzero(f2)[0].tolist())
print("valid (|y|,pT) bins:", int(valid.sum()), "per y:", valid.sum(axis=1).tolist())
print("par (s0,n0,c) per |y| bin:"); print(par)
print("e1", e1); print("e2", e2)
np.savez(OUT + r"\fit.npz", par=par, e1=e1, e2=e2, fit_passes=passes, change=change, free1=f1, free2=f2, valid=valid)
print("time", time.time()-t0)
