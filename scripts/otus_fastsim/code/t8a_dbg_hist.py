import numpy as np, os, sys
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\src'))
from otus_fastsim.anchors import cells as cg, fit as af
d = np.load(os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure','chain_o_conia_ups1s.npz'))
gb = d['ups__global_bin']; w = d['ups__weight']
nb = 2500; cell = gb//nb; idx = gb - cell*nb
lo,hi,wd = af.WINDOWS['ups']; cent = af.bin_centers(lo,hi,wd)
for c in (1, 6, 11):
    m = cell == c
    y = np.bincount(idx[m], weights=w[m], minlength=nb)
    n = np.bincount(idx[m], minlength=nb)
    top = np.argsort(y)[-5:][::-1]
    print('cell', c, 'entries', int(n.sum()), 'sumw', round(float(y.sum()),1), 'max bin', round(float(y.max()),1))
    for t in top:
        print('   bin', t, 'm=%.4f' % cent[t], 'y=%.1f' % y[t], 'n=%d' % n[t])
    mid = np.argsort(np.abs(cent-9.46))[:1][0]
    print('   local: ', [(round(float(cent[k]),3), round(float(y[k]),1), int(n[k])) for k in range(mid-6, mid+7)])