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
print('bins y>0', int((h>0).sum()), 'of', nb)
print('sumw2 quantiles', np.round(np.quantile(s2[h>0], [0.01,0.05,0.25,0.5,0.75,0.99]), 10))
for label, v in [('sumw2', s2), ('floor y', np.maximum(s2, h)), ('unit', np.ones_like(s2))]:
    r = af.fit_upsilon_joint(h, alpha=1.38183, n=29.8538, sumw2=v)
    print(label, 'conv', r.converged, 'mu %.4f sig %.4f chi2/ndf %.3g' % (r.params[3], r.params[4], r.chi2_ndf), 'bound', [k for k,vv in r.at_bound.items() if vv])
# Poisson on weighted counts (not statistically right, diagnostic only)
r = af.fit_upsilon_joint(h, alpha=1.38183, n=29.8538, sumw2=None)
print('poisson', 'conv', r.converged, 'mu %.4f sig %.4f chi2/ndf %.3g' % (r.params[3], r.params[4], r.chi2_ndf), 'bound', [k for k,vv in r.at_bound.items() if vv])