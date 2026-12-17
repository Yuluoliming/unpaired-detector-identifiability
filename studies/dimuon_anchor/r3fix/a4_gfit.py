
import sys, json, numpy as np
sys.path.insert(0, 'code')
import importlib
m = importlib.import_module('ml.analytic_jacobian')
cells = m.load_cells()
acc, n_pairs = m.scan_data()
tot = acc.sum(axis=0)
G0 = m.G_from_moments(tot, m.THETA0, 0.0)
Gf = m.G_from_moments(tot, m.TH_FIT, m.S_FIT)
w0,J0,_ = m.jac_from_G(G0, m.THETA0)
wf,Jf,_ = m.jac_from_G(Gf, m.TH_FIT)
Jnf = Jf*m.THETA0/wf[:,None]
err = m.err_measured(cells)
st = m.fisher_stats(Jnf[err<1e8], err[err<1e8])
print('G0 a0 head:', G0[:3,0])
print('Gf a0 head:', Gf[:3,0])
print('w ratio head:', (wf/w0)[:5])
print('marg fit:', st['marginal_pct'])
print('marg t0 :', m.fisher_stats(m.jac_from_G(G0,m.THETA0)[2]*0+J0*np.array(m.THETA0)/w0[:,None], err)[ 'marginal_pct'])
