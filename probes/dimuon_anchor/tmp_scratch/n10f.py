# -*- coding: utf-8 -*-
import json
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_statistics.json"]:
    d=json.load(open(f,encoding="utf-8")); print("==",f,list(d.keys()))
    print(json.dumps(d,ensure_ascii=False)[:1800])
