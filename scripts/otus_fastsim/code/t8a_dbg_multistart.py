import numpy as np, os, sys
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\src'))
from otus_fastsim.anchors import cells as cg, fit as af
d = np.load(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure",'chain_o_conia_ups1s.npz'))
gb = d['ups__global_bin']; w = d['ups__weight']; nb = 2500
y = np.bincount(gb, weights=w, minlength=20*nb).reshape(20, nb)
v = np.bincount(gb, weights=w**2, minlength=20*nb).reshape(20, nb)
sel = [cg.cell_index(i,j) for (i,j) in cg.cells_for('onia')]
Y = y[sel].sum(0); V = v[sel].sum(0)
r = af.multi_start(af.fit_upsilon_joint, Y, alpha=1.38183, n=29.8538, sumw2=V)
print('MERGED O: sigma=%.4f mu=%.4f obj=%.4g chi2/ndf=%.4g starts=%s best=%s' % (r.params[4], r.params[3], r.objective, r.chi2_ndf, r.extra['sigma0_starts'], r.extra['sigma0_best']))
e = np.load(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure",'chain_e_ups1s_smoke2_nominal_none.npz'))
gb2 = e['global_bin']; w2 = e['weight']
y2 = np.bincount(gb2, weights=w2, minlength=20*nb).reshape(20,nb)
v2 = np.bincount(gb2, weights=w2**2, minlength=20*nb).reshape(20,nb)
YE = y2[sel].sum(0); VE = v2[sel].sum(0)
re = af.multi_start(af.fit_upsilon_joint, YE, alpha=1.38183, n=29.8538, sumw2=VE)
print('MERGED E: sigma=%.4f mu=%.4f obj=%.4g best=%s' % (re.params[4], re.params[3], re.objective, re.extra['sigma0_best']))
print('per-cell (sigma O / sigma E):')
for cell in sel:
    ro = af.multi_start(af.fit_upsilon_joint, y[cell], alpha=1.38183, n=29.8538, sumw2=v[cell])
    rE = af.multi_start(af.fit_upsilon_joint, y2[cell], alpha=1.38183, n=29.8538, sumw2=v2[cell])
    print('  cell%2d nO=%9.1f sigO=%.4f muO=%.4f | nE=%9.1f sigE=%.4f muE=%.4f' % (cell, y[cell].sum(), ro.params[4], ro.params[3], y2[cell].sum(), rE.params[4], rE.params[3]))