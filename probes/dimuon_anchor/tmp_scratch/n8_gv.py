# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_verdict.json",encoding="utf-8"))
for i,x in enumerate(d["attempts_and_what_they_taught"]):
    print(i, json.dumps(x,ensure_ascii=False)[:900])
