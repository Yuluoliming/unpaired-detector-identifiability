# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json",encoding="utf-8"))
print("rows",len(d["rows"]))
print(json.dumps(d["rows"][0],indent=1)[:1200])
print("closure_by_region keys",list(d["closure_by_region"].keys()))
for reg in d["closure_by_region"]:
    r=d["closure_by_region"][reg]
    print("--",reg,list(r.keys()))
    for k,v in r.items():
        if isinstance(v,list):
            print(k,"len",len(v),"first",json.dumps(v[0])[:500])
