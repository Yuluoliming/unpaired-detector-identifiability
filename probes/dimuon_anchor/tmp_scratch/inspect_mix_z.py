# -*- coding: utf-8 -*-
import json,numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_mixture_fwhm.json',encoding='utf-8'))
print(json.dumps(d,indent=1)[:3000])
z=np.load('D:/otus_program_data/dimuon_anchor/zpriors/dimuon_zprior.npz',allow_pickle=True)
print('KEYS',list(z.keys()))
for k in z.keys():
    a=z[k]
    print(k,a.shape,float(np.median(a)) if a.dtype.kind in 'fi' else a.dtype)
