# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_closure_summary.json",encoding="utf-8"))
print(list(d.keys()))
print(json.dumps(d["rows"][0],indent=1)[:400])
