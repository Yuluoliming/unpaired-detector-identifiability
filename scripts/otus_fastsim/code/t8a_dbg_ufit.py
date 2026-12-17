import numpy as np, os, sys
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\src'))
from otus_fastsim.anchors import cells as cg
from otus_fastsim.anchors import fit as af
p = os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure','chain_o_conia_ups1s.npz')
d = np.load(p)
gb = d['ups__global_bin']; w = d['ups__weight']
nb = 2500; cell = gb//nb; idx = gb - cell*nb
sel = [cg.cell_index(i,j) for (i,j) in cg.cells_for('onia')]
m = np.isin(cell, sel)
h = np.bincount(idx[m], weights=w[m], minlength=nb)
s2 = np.bincount(idx[m], weights=w[m]**2, minlength=nb)
lo,hi,step = af.WINDOWS['ups']
cent = lo + step*(np.arange(nb)+0.5)
print('total counts', h.sum(), 'entries', m.sum())
top = np.argsort(h)[-8:][::-1]
for k in top: print('bin', k, 'm=%.4f' % cent[k], 'h=%.2f' % h[k], 'sumw2=%.3e' % s2[k], 'neff=%.2f' % (h[k]**2/max(s2[k],1e-300)))
res = af.fit_upsilon_joint(h, alpha=1.38183, n=29.8538, sumw2=s2)
print('merged ups fit: conv', res.converged, 'chi2/ndf', res.chi2_ndf)
print('params', res.params, res.at_bound)