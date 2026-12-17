# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json",encoding="utf-8"))
print(list(d.keys()))
for k,v in d.items():
    if not isinstance(v,(dict,list)): print(k,v)
print("core_shape keys",list(d.get("core_shape",{}).keys()))
for k,v in d.get("core_shape",{}).items():
    print(" ",k,json.dumps(v)[:400])
print("models",json.dumps(d.get("models"),indent=1)[:900])
