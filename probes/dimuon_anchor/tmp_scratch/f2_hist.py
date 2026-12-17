# -*- coding: utf-8 -*-
import json,numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json',encoding='utf-8'))
for sl in d['regions']['jpsi']['slices']:
    if sl['apt']==[40,200] and sl['abseta']==[1.8,2.4]:
        print(json.dumps(sl,indent=1))
z=np.load('D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz',allow_pickle=True)
print('keys',len(z.files))
for k in z.files[:20]: print(k, z[k].shape, z[k].dtype)
