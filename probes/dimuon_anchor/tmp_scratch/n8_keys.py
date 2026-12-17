# -*- coding: utf-8 -*-
import json
hv=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",encoding="utf-8"))
print(json.dumps(hv["regions"]["jpsi"]["rows"][0],indent=1)[:900])
se=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json",encoding="utf-8"))
print(json.dumps(se["rows"][0],indent=1)[:600])
print(se["closure"].keys())
print(json.dumps(se["closure_by_region"]["jpsi"],indent=1)[:600])
