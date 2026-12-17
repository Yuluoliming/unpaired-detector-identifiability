# -*- coding: utf-8 -*-
import numpy as np
h=np.load('D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz',allow_pickle=True)
arr=h['h_jpsi']; e=h['m_edges_jpsi']; c=0.5*(e[:-1]+e[1:])
for lo,hi,inc in [(3.0,3.2,True),(3.0,3.2,False),(3.0,3.2000001,False)]:
    sel=(c>=lo)&(c<=hi) if inc else (c>=lo)&(c<hi)
    print(lo,hi,inc,sel.sum(),float(arr[sel,3,4].sum()))
print('bins around 3.2:')
for i in range(1295,1310): print(i,e[i],e[i+1],arr[i,3,4])
print('sum 3.0-2 decimal hist:', float(arr[(c>=3.0)&(c<=3.2),3,4].sum()))
