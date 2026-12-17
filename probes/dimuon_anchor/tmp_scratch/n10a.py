# -*- coding: utf-8 -*-
import json,glob,os
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/truth_construction_shift.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_sigma_phi.json"]:
    if os.path.exists(f):
        d=json.load(open(f,encoding="utf-8")); print("==",f); print(json.dumps(d,ensure_ascii=False)[:2600])
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",encoding="utf-8"))
print("== z_cellwise keys",list(d.keys()))
print(json.dumps({k:d[k] for k in d if k!="rows" and k!="cells"},ensure_ascii=False)[:1200])
print("rows?",len(d.get("rows",[])), "cells?",len(d.get("cells",[])))
print(json.dumps(d.get("rows",d.get("cells"))[:2],ensure_ascii=False)[:1800])
