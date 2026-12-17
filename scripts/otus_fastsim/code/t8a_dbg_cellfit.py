import os, sys
import numpy as np
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\src'))
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code'))
import importlib.util
spec = importlib.util.spec_from_file_location('cmp', os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code','t8a_u6_compare.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
e = m.load_chain(os.path.join(m.PROJECT,'work','closure','chain_e_ups1s_smoke2_nominal_none.npz'),'ups')
o = m.load_chain(os.path.join(m.PROJECT,'work','closure','chain_o_conia_ups1s.npz'),'ups')
sel = m.cells_of('ups')
co, s2o = m.hist_one(o,'ups1s',sel,None)
ce, s2e = m.hist_one(e,'ups1s',sel,None)
print('total counts O', co.sum(), 'E', ce.sum())
for c in sel:
    cco = np.zeros((20, m.nbins('ups1s'))); cco[c] = co[c]
    cce = np.zeros((20, m.nbins('ups1s'))); cce[c] = ce[c]
    f1 = m.fit_one(cco, np.zeros_like(cco), 'ups1s', 1.38183, 29.8538)
    f2 = m.fit_one(cce, np.zeros_like(cce), 'ups1s', 1.38183, 29.8538)
    p1 = {k: (round(v,4) if isinstance(v,float) else v) for k,v in f1.params.items()}
    p2 = {k: (round(v,4) if isinstance(v,float) else v) for k,v in f2.params.items()}
    print('cell', c, 'nO', round(float(cco[c].sum()),1), 'nE', round(float(cce[c].sum()),1))
    print('   O', p1, f1.converged)
    print('   E', p2, f2.converged)