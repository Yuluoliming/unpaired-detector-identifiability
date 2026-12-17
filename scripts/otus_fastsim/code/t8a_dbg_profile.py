import numpy as np, os, sys, time
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\src'))
from otus_fastsim.anchors import cells as cg, fit as af
d = np.load(os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure','chain_o_conia_ups1s.npz'))
gb = d['ups__global_bin']; w = d['ups__weight']; nb = 2500
y = np.bincount(gb, weights=w, minlength=20*nb).reshape(20, nb)
v = np.bincount(gb, weights=w**2, minlength=20*nb).reshape(20, nb)
sel = [cg.cell_index(i,j) for (i,j) in cg.cells_for('onia')]
Y = y[sel].sum(0); V = v[sel].sum(0)
print('occupied bins', int((Y>0).sum()), 'sumw', round(float(Y.sum()),1))
print('sigma_fix   mu        A1        b0      chi2        chi2/ndf   conv')
for s in (0.0005, 0.005, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.25):
    t=time.time()
    r = af.fit_upsilon_joint(Y, alpha=1.38183, n=29.8538, sumw2=V, sigma_bounds=(s, s*(1+1e-9)))
    print('%7.4f  %9.4f %9.1f %8.2f %12.4g %8.3f  %s  (%.1fs)' % (s, r.params[3], r.params[0], r.params[5], r.chi2, r.chi2_ndf, r.converged, time.time()-t))