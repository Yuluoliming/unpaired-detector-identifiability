# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance_19cell.json",encoding="utf-8"))
print(list(d.keys()))
print(json.dumps(d.get("per_cell"),indent=1)[:2000])
print(json.dumps(d.get("cells"),indent=1)[:500])
