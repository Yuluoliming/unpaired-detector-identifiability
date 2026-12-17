import numpy as np, os, sys
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\src'))
from otus_fastsim.anchors import cells as cg, fit as af
d = np.load(os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure','chain_o_conia_ups1s.npz'))
gb = d['ups__global_bin']; w = d['ups__weight']; nb = 2500
y = np.bincount(gb, weights=w, minlength=20*nb).reshape(20, nb)
v = np.bincount(gb, weights=w**2, minlength=20*nb).reshape(20, nb)
sel = [cg.cell_index(i,j) for (i,j) in cg.cells_for('onia')]
Y = y[sel].sum(0); V = v[sel].sum(0)
lo,hi,wd = af.WINDOWS['ups']; cent = af.bin_centers(lo,hi,wd)
r = af.fit_upsilon_joint(Y, alpha=1.38183, n=29.8538, sumw2=V, sigma_bounds=(0.1, 0.1*(1+1e-9)))
p = r.params; print('params', np.round(p,6))
# rebuild model with same internals as fit.py
m1,m2,m3 = 9.4603, 10.02326, 10.3551
cb = af.CrystalBall(1.38183, 29.8538, m1)
mu, sig = p[3], p[4]
sig1 = sig
def cbx(m, mu_, s_):
    return af.CrystalBall(1.38183, 29.8538, mu_)(cent, s_) if False else None
print('occupied', int((Y>0).sum()))
top = np.argsort(V)[:6]
print('smallest-variance bins:')
for t in top: print('  bin %4d m=%.4f y=%.3e v=%.3e' % (t, cent[t], Y[t], V[t]))
idx = np.where(Y>0)[0]
print('y>0 bins', len(idx), 'y range', Y[idx].min(), Y[idx].max(), 'v range', V[idx].min(), V[idx].max())
print('v quantiles (occupied):', np.round(np.percentile(V[idx],[0.1,1,5,25,50,75,99]),6))
print('in-window y sum by decile of v:')
order = idx[np.argsort(V[idx])]
for k in range(10):
    seg = order[k*len(order)//10:(k+1)*len(order)//10]
    print('  seg%2d  v_med=%.2e  y_sum=%.3e  sum(v)=%.2e' % (k, np.median(V[seg]), Y[seg].sum(), V[seg].sum()))