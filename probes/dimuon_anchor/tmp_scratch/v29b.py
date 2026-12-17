# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_prior/hist_validation.json",encoding="utf-8"))
print(type(d["regions"]), list(d["regions"].keys()))
for k,v in d["regions"].items():
    print(k, list(v.keys()) if isinstance(v,dict) else type(v))
