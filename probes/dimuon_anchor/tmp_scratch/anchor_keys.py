# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_mixture_fwhm.json",encoding="utf-8"))
print(list(d.keys()))
for k in d:
    if "summary" in k or "mixture" in k or "fwhm" in k or "cross" in k:
        print("\n",k,json.dumps(d[k],indent=1)[:3000])
