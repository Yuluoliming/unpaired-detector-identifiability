import time, json, numpy as np
from lib import *
t0 = time.time()
K = r"D:\otus_program_data\weights_background_review_kit\j"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV20"
par = np.load(OUT + r"\fit.npz")["par"]
m = np.load(K + r"\model_rows.npz")
mass = m["mass"].astype(np.float64)
win = (mass >= 2.95) & (mass < 3.25)
del mass
pt_pre = m["pt_pre"].astype(np.float64)
absy_pre = m["absy_pre"].astype(np.float64)
mulo = m["mu_lo"].astype(np.float64)
muhi = m["mu_hi"].astype(np.float64)
above = (mulo >= 8) & (muhi >= 13)
b = (pt_pre/30)**4
x = np.log(pt_pre/30)
# nodes
sel = win & above
yb = binof(absy_pre[sel], Y, True)
wstep = b[sel]*np.exp(curve(x[sel], par[yb]))
yc = nodes_from(yb, absy_pre[sel], wstep)
print("yc", yc, "monotone:", bool(np.all(np.diff(yc) > 0)))
w0 = np.zeros(len(b))
ia = np.nonzero(above)[0]
w0[ia] = w0_rows(b[ia], x[ia], absy_pre[ia], par, yc)
print("w0 sum", w0.sum(), "nonfinite", int((~np.isfinite(w0)).sum()), "w0>0 rows", int((w0 > 0).sum()))
# tables
d = np.load(K + r"\data_rows.npz")
d = {k_: d[k_] for k_ in d.files}
v = data_v(d, json.load(open(K + r"\c_per_cell.json")))
s = (d["mu_lo"] >= 8) & (d["mu_hi"] >= 13)
i1 = (binof(d["mu_lo"][s], E_LO, True)*20 + binof(d["mu_hi"][s], E_HI, True))*9 + binof(d["absy"][s], YT, True)
i2 = binof(d["dphi"][s], DP, True)*8 + binof(d["abs_eta_hi"][s], EH, True)
g1 = np.maximum(np.bincount(i1, weights=v[s], minlength=21*20*9), 0)
g2 = np.bincount(i2, weights=v[s], minlength=13*8)
print("g1 total", g1.sum(), "filled", int((g1 > 0).sum()), " g2 total", g2.sum(), "g2>=100:", int((g2 >= 100).sum()))
fit = (w0 > 0) & win
fi = np.nonzero(fit)[0]
print("fit rows", len(fi))
mlo = binof(mulo, E_LO, True); mhi = binof(muhi, E_HI, True)
absy = m["absy"].astype(np.float64)
t1b = (mlo*20 + mhi)*9 + binof(absy, YT, True)
t2b = binof(m["dphi"].astype(np.float64), DP, True)*8 + binof(m["abs_eta_hi"].astype(np.float64), EH, True)
del mlo, mhi, absy
T1f, T2f, rounds, move = rake(w0[fi], t1b[fi], t2b[fi], g1, g2)
print("rake rounds", rounds, "last move", move)
T1 = T1f.reshape(21, 20, 9); T2 = T2f.reshape(13, 8)
print("T1 zeros:", int((T1f == 0).sum()), "of", T1f.size, " T2 zeros:", int((T2f == 0).sum()), "of", T2f.size)
w = w0*T1f[t1b]*T2f[t2b]
print("w sum", w.sum(), "nonfinite", int((~np.isfinite(w)).sum()), "w0 nonfinite", int((~np.isfinite(w0)).sum()))
print("T1/T2 nonfinite", int((~np.isfinite(T1f)).sum()), int((~np.isfinite(T2f)).sum()))
f = np.load(OUT + r"\fit.npz")
np.savez(OUT + r"\answers.npz", par=par.astype(np.float64), e1=f["e1"], e2=f["e2"], fit_passes=np.float64(f["fit_passes"]), yc=yc,
         T1=T1, T2=T2, rake_rounds=np.float64(rounds), w0_sum=np.float64(w0.sum()), w_first=w[:200000].astype(np.float64), w_sum=np.float64(w.sum()))
a = np.load(OUT + r"\answers.npz")
print({k: a[k].shape for k in a.files})
print("time", time.time()-t0)
