# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_consistency.json",encoding="utf-8"))
for s in d["per_slice"]:
    if s["region"] in ("z","ups2s") or s["anchor_MeV"]>600:
        print(s)
