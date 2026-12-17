# -*- coding: utf-8 -*-
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_mixture_fwhm.json',encoding='utf-8'))
print(list(d.keys()))
for k,v in d.items():
    if k!='cells': print('##',k,json.dumps(v,indent=1)[:1500])
