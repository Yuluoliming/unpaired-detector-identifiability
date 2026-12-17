# -*- coding: utf-8 -*-
import os,json,re
keys=['power','injection','nuisance','pass','slope']
for root,dirs,files in os.walk('results'):
    for fn in files:
        if fn.endswith('.json') and any(k in fn.lower() for k in keys):
            print(os.path.join(root,fn))
print('='*30)
for p in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_anchor_widths.json']:
    d=json.load(open(p,encoding='utf-8'))
    print('###',p,list(d.keys()))
    print(json.dumps(d,indent=1)[:3500])
