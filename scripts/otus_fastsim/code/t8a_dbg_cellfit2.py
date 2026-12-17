import numpy as np, os, sys
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\src'))
from otus_fastsim.anchors import cells as cg, fit as af
def ch(p):
    d = np.load(p); return d
o = ch(os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure','chain_o_conia_ups1s.npz'))
e = ch(os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure','chain_e_ups1s_smoke2_nominal_none.npz'))
nb = 2500
sel = [cg.cell_index(i,j) for (i,j) in cg.cells_for('onia')]
def hist(gb, w, cell):
    m = (gb//nb) == cell
    idx = gb[m] - cell*nb
    y = np.bincount(idx, weights=w[m], minlength=nb)
    v = np.bincount(idx, weights=w[m]**2, minlength=nb)
    return y, v
print('cell  nO      sigO    muO     |  nE     sigE    muE')
for cell in sel:
    yo, vo = hist(o['ups__global_bin'], o['ups__weight'], cell)
    ye, ve = hist(e['global_bin'], e['weight'], cell)
    ro = af.fit_upsilon_joint(yo, alpha=1.38183, n=29.8538, sumw2=vo)
    re = af.fit_upsilon_joint(ye, alpha=1.38183, n=29.8538, sumw2=ve)
    print('%2d  %8.1f %7.4f %8.4f  | %7.1f %7.4f %8.4f' % (cell, yo.sum(), ro.params[4], ro.params[3], ye.sum(), re.params[4], re.params[3]))