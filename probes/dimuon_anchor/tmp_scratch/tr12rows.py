# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json",encoding="utf-8"))
print(json.dumps(d["train12_rows"][:3],ensure_ascii=False,indent=1))
print("n",len(d["train12_rows"]))
