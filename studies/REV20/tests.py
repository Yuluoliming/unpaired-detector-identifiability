import numpy as np, sys
from lib import *
rng = np.random.default_rng(12345)
print("PT edges:", len(PT), PT[:3], PT[-3:]); print("PRE:", len(PRE), PRE[0], PRE[-1])
# test 1
par0 = np.array([1.0, 4.0, 0.7])
h = 1e-6
print("T1 continuity L(XL-h), L(XL), L(XL+h):", curve(XL-h, par0), curve(XL, par0), curve(XL+h, par0))
sl_lo = (curve(XL-1e-7, par0)-curve(XL-2e-7, par0))/1e-7
sl_hi = (curve(XL+2e-7, par0)-curve(XL+1e-7, par0))/1e-7
print("slopes below/above XL (expect equal, = -(n0+c*XL)... ):", sl_lo, sl_hi, -(par0[1]+par0[2]*XL)-0.0)
ok = True
for x in [-2.0, -0.5, XL-0.1, XL, XL+0.3, 0.7]:
    p = np.array([0.3, 3.9, 0.8])
    g = design_row(np.array(x))
    fd = np.array([(curve(x, p+h*np.eye(3)[k])-curve(x, p-h*np.eye(3)[k]))/(2*h) for k in range(3)])
    err = np.abs(fd-g).max(); ok &= err < 1e-6
    print(f" x={x:.3f} derivative row vs finite diff max err {err:.2e}")
print("TEST1", "PASS" if ok and abs(sl_lo-sl_hi) < 1e-5 else "FAIL")
# test 2
npre = 120
ipre, iy, ilo, ihi = np.meshgrid(np.arange(npre), np.arange(7), np.arange(7, 15), np.arange(13, 20), indexing="ij")
ipre, iy, ilo, ihi = [a.ravel() for a in (ipre, iy, ilo, ihi)]
ptc = np.sqrt(PRE[ipre]*PRE[ipre+1])*np.exp(rng.normal(0,0.03,size=ipre.size)); ipt = binof(ptc, PT)
ipt = np.where((ipt<0)|(ipt>19), -1, ipt)
xg = np.log(np.sqrt(PRE[ipre]*PRE[ipre+1])/30)
B = (np.sqrt(PRE[ipre]*PRE[ipre+1])/30)**4*rng.uniform(0.5, 1.5, size=ipre.size)
parT = np.array([[0.5+0.05*j, 4.2-0.1*j, 0.6+0.03*j] for j in range(7)])
e1T = np.ones(21); e1T[7:15] = np.linspace(0.3, 0.9, 8)
e2T = np.ones(20); e2T[12:20] = np.linspace(0.4, 1.0, 8)
G = dict(B=B, xg=xg, ilo=ilo, ihi=ihi, ipt=ipt, iy=iy)
W = B*np.exp(curve(xg, parT[iy]))*e1T[ilo]*e2T[ihi]
scale = 2e6/W.sum()
mu = W*scale
dat = rng.poisson(mu).astype(float)
d_lo = np.bincount(ilo, weights=dat, minlength=21); d_hi = np.bincount(ihi, weights=dat, minlength=20)
hb = ipt>=0
d_pt = np.bincount((iy*20+ipt)[hb], weights=dat[hb], minlength=140).reshape(7, 20); v_pt = d_pt.copy()
par, e1, e2, passes, change, f1, f2, valid = fit_spectrum(G, d_lo, d_hi, d_pt, v_pt)
print("passes", passes, "change", change)
print("fit par:"); print(np.round(par, 3)); print("true par (s0 shifted by ln(scale)=%.3f, s0 is degenerate with e1,e2 norm):" % np.log(scale)); print(np.round(parT, 3))
dn0 = par[:, 1]-parT[:, 1]; dc = par[:, 2]-parT[:, 2]
print("dn0", np.round(dn0, 3), "dc", np.round(dc, 3))
Wf = B*np.exp(curve(xg, par[iy]))*e1[ilo]*e2[ihi]
mpt = np.bincount((iy*20+ipt)[hb], weights=Wf[hb], minlength=140).reshape(7, 20)
mutpt = np.bincount((iy*20+ipt)[hb], weights=mu[hb], minlength=140).reshape(7, 20)
pull = (mpt-mutpt)[valid]/np.sqrt(mutpt[valid])
print(" pulls of fitted model vs true mean: rms %.3f max %.3f n=%d" % (np.sqrt((pull**2).mean()), np.abs(pull).max(), valid.sum()))
print(" total pred/truth", Wf.sum()/mu.sum())
# shape check at group level: relative difference of per-(ipre,iy) predicted vs true
sh = np.bincount(ipre*7+iy, weights=Wf, minlength=840)/np.bincount(ipre*7+iy, weights=mu, minlength=840)
print(" per-(pre,y) pred/truth range:", sh.min(), sh.max())
print("TEST2", "PASS" if np.abs(pull).max() < 4 and 0.9 < sh.min() and sh.max() < 1.1 else "CHECK")
# test 3
N = 400000
t1b = rng.integers(0, 21*20*9, size=N); t2b = rng.integers(0, 13*8, size=N)
w0 = rng.uniform(0.5, 2, size=N)
f1T = rng.uniform(0.5, 1.5, size=21*20*9); f2T = rng.uniform(0.5, 1.5, size=13*8)
g1 = np.bincount(t1b, weights=w0*f1T[t1b]*f2T[t2b], minlength=21*20*9)
g2 = np.bincount(t2b, weights=w0*f1T[t1b]*f2T[t2b], minlength=13*8)
T1, T2, rounds, move = rake(w0, t1b, t2b, g1, g2, maxit=500, tol=1e-10)
m1f = np.bincount(t1b, weights=w0*T1[t1b]*T2[t2b], minlength=g1.size)
m2f = np.bincount(t2b, weights=w0*T1[t1b]*T2[t2b], minlength=g2.size)
print("rounds", rounds, "move", move)
a = np.abs(m1f/g1-1)[g1 > 0].max(); b_ = np.abs(m2f/g2-1)[g2 >= 100].max()
print("max rel diff m1 vs g1:", a, " m2 vs g2:", b_)
print("TEST3", "PASS" if a < 1e-4 and b_ < 1e-4 else "FAIL")
