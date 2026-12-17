import numpy as np, os, sys
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_fastsim','repo','src'))
from otus_fastsim.anchors import cells as cg, fit as af
root = r'C:\Users\AhrixMarin\Desktop\otus_fastsim'
d = np.load(os.path.join(root,'work','closure','chain_o_conia_ups1s.npz'))
gb = d['ups__global_bin']; w = d['ups__weight']; nb = 2500
y = np.bincount(gb, weights=w, minlength=20*nb).reshape(20, nb)
v = np.bincount(gb, weights=w**2, minlength=20*nb).reshape(20, nb)
sel = [cg.cell_index(i,j) for (i,j) in cg.cells_for('onia')]
Y = y[sel].sum(0); V = v[sel].sum(0)
kw = dict(alpha=1.38183, n=29.8538, sumw2=V)
rf = af.fit_upsilon_joint(Y, **kw)
print('free       : sig=%.4f mu=%.4f obj=%.6g conv=%s' % (rf.params[4], rf.params[3], rf.objective, rf.converged))
r9 = af.fit_upsilon_joint(Y, sigma_bounds=(0.09, 0.09), **kw)
print('fixed 0.09 : sig=%.4f mu=%.4f obj=%.6g' % (r9.params[4], r9.params[3], r9.objective))
r2 = af.fit_upsilon_joint(Y, p0=r9.params, **kw)
print('restart    : sig=%.4f mu=%.4f obj=%.6g' % (r2.params[4], r2.params[3], r2.objective))
best = r9 if r9.objective <= r2.objective else r2
print('best of both: sig=%.4f mu=%.4f obj=%.6g' % (best.params[4], best.params[3], best.objective))
p = best.params; print('params', np.round(p,5))