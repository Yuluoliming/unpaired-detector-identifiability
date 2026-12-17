# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_mixture_fwhm.json",encoding="utf-8"))
r=d["results"]
print(type(r), list(r.keys())[:10] if isinstance(r,dict) else len(r))
print(json.dumps(r,indent=1)[:5000])
