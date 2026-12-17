# -*- coding: utf-8 -*-
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_isolation.json',encoding='utf-8'))
print(list(d.keys()))
print(json.dumps(d,indent=1)[:2500])
