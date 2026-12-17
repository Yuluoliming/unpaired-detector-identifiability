import numpy as np, os
p = os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure')
o = np.load(os.path.join(p,'chain_o_conia_ups1s.npz'))
w = o['ups__weight']
print('O n', w.size, 'w min', w.min(), 'max', w.max(), 'mean', w.mean(), 'sum', w.sum())
e = np.load(os.path.join(p,'chain_e_ups1s_smoke2_nominal_none.npz'))
we = e['weight']
print('E n', we.size, 'w min', we.min(), 'max', we.max(), 'mean', we.mean())
gb = o['ups__global_bin']; nb = 2500; cell = gb//nb
print('O cells', np.unique(cell)[:20])
h = np.bincount(gb[cell==7]%nb, weights=w[cell==7], minlength=nb)
print('cell7 counts sum', h.sum(), 'max bin', h.max())