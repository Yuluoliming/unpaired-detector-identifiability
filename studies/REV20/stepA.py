import time, numpy as np, json
from lib import *
t0 = time.time()
K = r"D:\otus_program_data\weights_background_review_kit\j"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV20"
m = np.load(K + r"\model_rows.npz")
print("keys", m.files)
mass = m["mass"].astype(np.float64)
N = len(mass)
print("rows", N, "dtype", m["mass"].dtype)
win = (mass >= 2.95) & (mass < 3.25)
del mass
nwin = int(win.sum())
print("in window", nwin)
mulo = m["mu_lo"].astype(np.float64)
muhi = m["mu_hi"].astype(np.float64)
above = (mulo >= 8) & (muhi >= 13)
print("above steps", int(above.sum()), "window and above", int((win & above).sum()))
pt_pre = m["pt_pre"].astype(np.float64)
absy_pre = m["absy_pre"].astype(np.float64)
pt = m["pt"].astype(np.float64)
idx = np.nonzero(win)[0]
b = (pt_pre[idx]/30)**4
x = np.log(pt_pre[idx]/30)
ilo = binof(mulo[idx], E_LO, True)
ihi = binof(muhi[idx], E_HI, True)
ipt = binof(pt[idx], PT)
ipt = np.where((ipt < 0) | (ipt >= 20), -1, ipt)
n_nobin = int((ipt < 0).sum())
ipre = binof(pt_pre[idx], PRE, True)
iy = binof(absy_pre[idx], Y, True)
key = (((ipre*7 + iy)*21 + ilo)*20 + ihi)*21 + (ipt + 1)
print("rows with no PT bin (window)", n_nobin, " non-finite b/x:", int((~np.isfinite(b)).sum()), int((~np.isfinite(x)).sum()))
uk, inv = np.unique(key, return_inverse=True)
B = np.bincount(inv, weights=b)
BX = np.bincount(inv, weights=b*x)
ng = len(uk)
print("groups", ng)
k = uk.copy()
ipt_g = (k % 21) - 1; k //= 21
ihi_g = k % 20; k //= 20
ilo_g = k % 21; k //= 21
iy_g = k % 7; k //= 7
ipre_g = k
xg = BX/B
keep = (E_LO[ilo_g] >= 8.5) & (E_HI[ihi_g] >= 13.5)
print("kept groups", int(keep.sum()))
np.savez(OUT + r"\groups.npz", B=B[keep], xg=xg[keep], ilo=ilo_g[keep], ihi=ihi_g[keep], ipt=ipt_g[keep], iy=iy_g[keep], ipre=ipre_g[keep],
         ngroups=ng, nrows=N, nwin=nwin, n_nobin=n_nobin)
# w_step and nodes
print("time", time.time()-t0)
d = np.load(K + r"\data_rows.npz")
cj = json.load(open(K + r"\c_per_cell.json"))
print("data keys", d.files, "pairs", len(d["region"]))
d = {k_: d[k_] for k_ in d.files}
v = data_v(d, cj)
ab_d = (d["mu_lo"] >= 8) & (d["mu_hi"] >= 13)
print("data above steps", int(ab_d.sum()), "sum v", v.sum(), "sum v2", (v**2).sum(), "data pairs total", len(v))
print("cells in json", cj["cells"], "cells in data", np.unique(d["cell"]).tolist(), "region counts", {int(r): int((d['region'] == r).sum()) for r in np.unique(d['region'])})
# histograms (5.3)
s = (d["mu_lo"] >= 8.5) & (d["mu_hi"] >= 13.5)
dl = binof(d["mu_lo"][s], E_LO, True); dh = binof(d["mu_hi"][s], E_HI, True)
d_lo = np.bincount(dl, weights=v[s], minlength=21)
d_hi = np.bincount(dh, weights=v[s], minlength=20)
dy = binof(d["absy"][s], Y, True); dp = binof(d["pt"][s], PT)
okp = (dp >= 0) & (dp < 20)
d_pt = np.bincount((dy*20 + dp)[okp], weights=v[s][okp], minlength=140).reshape(7, 20)
v_pt = np.bincount((dy*20 + dp)[okp], weights=(v[s]**2)[okp], minlength=140).reshape(7, 20)
print("pairs in 5.3 selection", int(s.sum()), "with PT bin", int(okp.sum()))
np.savez(OUT + r"\datahist.npz", d_lo=d_lo, d_hi=d_hi, d_pt=d_pt, v_pt=v_pt, v_sum=v.sum(), v2_sum=(v**2).sum(), npairs=len(v), n_above=int(ab_d.sum()))
print("time", time.time()-t0)
