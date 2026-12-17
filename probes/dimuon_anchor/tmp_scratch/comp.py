# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_anchor_widths.json",encoding="utf-8"))
print(json.dumps(d.get("comparison"),ensure_ascii=False,indent=1))
