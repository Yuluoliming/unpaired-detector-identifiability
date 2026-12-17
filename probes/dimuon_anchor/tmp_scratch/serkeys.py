# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json",encoding="utf-8"))
print(list(d.keys()))
for k,v in d.items():
    if k!="rows":
        s=json.dumps(v,ensure_ascii=False)
        if "ratio" in s: print(k,s[:1000])
