# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain.json",encoding="utf-8"))
for i,r in enumerate(d["runs"]):
    print("RUN",i,list(r.keys()))
    for k,v in r.items():
        if k in ("training","anchors"): continue
        print(" ",k,json.dumps(v,ensure_ascii=False)[:800])
