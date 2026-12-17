# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/tail_sweep.json",encoding="utf-8"))
print(json.dumps(d["rows"][0],ensure_ascii=False))
