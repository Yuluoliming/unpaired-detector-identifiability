# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ensemble_bias.json",encoding="utf-8"))
print(json.dumps(d,ensure_ascii=False,indent=1)[:4000])
