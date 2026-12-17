# -*- coding: utf-8 -*-
import numpy as np, json
h=np.load('D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz',allow_pickle=True)
print(list(h.keys())[:6])
arr=h['h_jpsi']; edges=h['m_edges_jpsi']
print(arr.shape, edges[0], edges[-1], len(edges))
tot=float(arr[:,3,4].sum()); print('TOT',tot)
sel=(edges[:-1]>=3.0)&(edges[1:]<=3.2)
print('NBINS',sel.sum(), 'COUNTS',float(arr[sel,3,4].sum()))
# check first/last bin edges
print([ (edges[i],edges[i+1]) for i in np.where(sel)[0][:3]], [(edges[i],edges[i+1]) for i in np.where(sel)[0][-3:]])
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json',encoding='utf-8'))
print('ZMU',d['regions']['z']['inclusive']['fit']['mu'])
