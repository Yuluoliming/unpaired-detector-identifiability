import numpy as np, os, sys
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\src'))
from otus_fastsim.anchors import cells as cg, fit as af
d = np.load(os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure','chain_o_conia_ups1s.npz'))
gb = d['ups__global_bin']; w = d['ups__weight']
nb = 2500; cell = gb//nb; idx = gb - cell*nb
sel = [cg.cell_index(i,j) for (i,j) in cg.cells_for('onia')]
m = np.isin(cell, sel)
h = np.bincount(idx[m], weights=w[m], minlength=nb)
s2 = np.bincount(idx[m], weights=w[m]**2, minlength=nb)
res = af.fit_upsilon_joint(h, alpha=1.38183, n=29.8538, sumw2=s2)
lo,hi,wd = af.WINDOWS['ups']; x = af.bin_centers(lo,hi,wd)
p = res.params
print('y sum', h.sum(), 'A', p[:3])
print('chi2', res.chi2, 'ndf', res.ndf)
# rebuild model like the source
m1,m2,m3 = af.MASSES['ups1s'], af.MASSES['ups2s'], af.MASSES['ups3s']
shift=(0.0,m2-m1,m3-m1); ratio=(1.0,m2/m1,m3/m1)
cbs=[af.CrystalBall(1.38183,29.8538,mm) for mm in (m1,m2,m3)]
bkg=af.QuadraticBackground(x.mean())
mu = bkg(x, p[5], p[6], p[7])
for k,cb in enumerate(cbs): mu = mu + p[k]*cb(x, p[3]+shift[k], p[4]*ratio[k])
mu = np.maximum(mu, 1e-12)
chi2 = (h-mu)**2/mu
print('model sum', mu.sum(), 'max mu', mu.max(), 'min mu', mu.min())
top = np.argsort(chi2)[-5:][::-1]
for t in top: print('bin',t,'y=%.3f'%h[t],'mu=%.3e'%mu[t],'chi2=%.3e'%chi2[t])
print('bins with y>0 and mu<1e-3:', int(((h>0)&(mu<1e-3)).sum()))