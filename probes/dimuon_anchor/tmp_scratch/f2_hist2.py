# -*- coding: utf-8 -*-
import numpy as np
z=np.load('D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz',allow_pickle=True)
e=z['m_edges_jpsi']; h=z['h_jpsi']
print('edges',e[0],e[-1],len(e),'first widths',np.unique(np.round(np.diff(e),6))[:5])
ie,ip=3,4
print('cell total',h[:,ie,ip].sum())
for lo,hi in [(2.55,3.50),(2.9,3.3),(2.946,3.246),(3.0,3.2),(3.0,3.2+1e-9),(2.55,2.9),(3.3,3.5)]:
    m=(e[:-1]>=lo)&(e[:-1]<hi)
    print(lo,hi,'sum',h[m,ie,ip].sum(),'bins',m.sum())
print('all cells total',h.sum())
