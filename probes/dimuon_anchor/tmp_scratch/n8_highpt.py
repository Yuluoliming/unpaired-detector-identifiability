# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_highpt_seed40/summary.json",encoding="utf-8"))
print(list(d.keys()))
print(json.dumps(d["results"][0],indent=1)[:1400])
