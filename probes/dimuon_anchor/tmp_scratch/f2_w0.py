# -*- coding: utf-8 -*-
import json
p='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/w0_background_fraction.json'
d=json.load(open(p,encoding='utf-8'))
print(json.dumps(d,indent=1)[:6000])
