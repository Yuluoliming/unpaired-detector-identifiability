# -*- coding: utf-8 -*-
import json
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/eta_slope.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_apT_eta.json"]:
    d=json.load(open(f,encoding="utf-8")); print("==",f); print(json.dumps(d,ensure_ascii=False)[:1800])
