# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/gate_a_verdict.json",encoding="utf-8"))
pa=d["per_arm"]
print(type(pa),len(pa))
print(list(pa)[:8] if isinstance(pa,dict) else pa[:2])
print(json.dumps(pa,ensure_ascii=False)[:800])
