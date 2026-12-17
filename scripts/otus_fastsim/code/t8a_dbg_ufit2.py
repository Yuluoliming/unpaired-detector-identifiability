import numpy as np, os, sys
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\src'))
from otus_fastsim.anchors import cells as cg, fit as af
d = np.load(os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure','chain_o_conia_ups1s.npz'))
gb = d['ups__global_bin']; w = d['ups__weight']
nb = 2500; cell = gb//nb; idx = gb - cell*nb
sel = [cg.cell_index(i,j) for (i,j) in cg.cells_for('onia')]
m = np.isin(cell, sel)
# unweighted entry counts (each K_sim copy = 1)
h1 = np.bincount(idx[m], minlength=nb).astype(float)
s2_1 = h1.copy()
res = af.fit_upsilon_joint(h1, alpha=1.38183, n=29.8538, sumw2=s2_1)
print('unweighted-entry fit: conv', res.converged, 'chi2/ndf', res.chi2_ndf, 'params', np.round(res.params,4), res.at_bound)
# weighted with a floor: sumw2 = max(sumw2, y)
h = np.bincount(idx[m], weights=w[m], minlength=nb)
s2 = np.bincount(idx[m], weights=w[m]**2, minlength=nb)
res2 = af.fit_upsilon_joint(h, alpha=1.38183, n=29.8538, sumw2=np.maximum(s2, h))
print('floored chi2 fit: conv', res2.converged, 'chi2/ndf', res2.chi2_ndf, 'params', np.round(res2.params,4), res2.at_bound)
print('entries per bin: mean', h1.mean(), 'max', h1.max(), 'zero bins', int((h1==0).sum()))