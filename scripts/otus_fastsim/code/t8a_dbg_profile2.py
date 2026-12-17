import numpy as np, os, sys
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\src'))
from otus_fastsim.anchors import cells as cg, fit as af
d = np.load(os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure','chain_o_conia_ups1s.npz'))
gb = d['ups__global_bin']; w = d['ups__weight']; nb = 2500
y = np.bincount(gb, weights=w, minlength=20*nb).reshape(20, nb)
v = np.bincount(gb, weights=w**2, minlength=20*nb).reshape(20, nb)
sel = [cg.cell_index(i,j) for (i,j) in cg.cells_for('onia')]
Y = y[sel].sum(0); V = v[sel].sum(0)
lo,hi,wd = af.WINDOWS['ups']; xs = af.bin_centers(lo,hi,wd); x0 = float(np.mean(xs))
m1,m2,m3 = af.MASSES['ups1s'], af.MASSES['ups2s'], af.MASSES['ups3s']
shift=(0.0,m2-m1,m3-m1); ratio=(1.0,m2/m1,m3/m1)
cbs=[af.CrystalBall(1.38183,29.8538,m) for m in (m1,m2,m3)]; bkg=af.QuadraticBackground(x0)
def model(p):
    out=bkg(xs,p[5],p[6],p[7])
    for k,cb in enumerate(cbs): out=out+p[k]*cb(xs,p[3]+shift[k],p[4]*ratio[k])
    return out
mask=V>0
def obj(p):
    r=model(p)-Y; return float(np.sum(r[mask]**2/V[mask]))
print('sigma_fix  obj(weighted chi2)   mu        b0       b1      b2      chi2/ndf  conv')
for s in (0.0005, 0.01, 0.03, 0.05, 0.07, 0.09, 0.12, 0.16, 0.25, 0.4):
    r = af.fit_upsilon_joint(Y, alpha=1.38183, n=29.8538, sumw2=V, sigma_bounds=(s, s*(1+1e-9)))
    p=r.params
    print('%8.4f  %12.4g  %9.4f %8.3f %8.2f %8.2f  %8.2f  %s' % (s, obj(p), p[3], p[5], p[6], p[7], r.chi2_ndf, r.converged))
# also free-sigma fit: objective at the optimum
r = af.fit_upsilon_joint(Y, alpha=1.38183, n=29.8538, sumw2=V)
print('free fit: sigma=%.4f mu=%.4f obj=%.4g at_bound=%s' % (r.params[4], r.params[3], obj(r.params), sorted(r.at_bound)))