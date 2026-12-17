# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_verdict.json",encoding="utf-8"))
print(json.dumps(d,indent=1)[:7000])
