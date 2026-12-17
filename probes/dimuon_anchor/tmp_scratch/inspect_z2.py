# -*- coding: utf-8 -*-
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json',encoding='utf-8'))
print(d['regions'].keys())
z=d['regions']['z']
print(type(z), list(z.keys())[:10] if isinstance(z,dict) else len(z))
print(json.dumps(z,indent=1)[:3000])
