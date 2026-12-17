# -*- coding: utf-8 -*-
import json
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_closure_summary.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_uncertainties.json"]:
    d=json.load(open(f,encoding="utf-8"))
    print(f, {k:d[k] for k in list(d)[:8] if not isinstance(d[k],(list,dict))})
    print(" meta",d.get("meta") if isinstance(d.get("meta"),dict) else "")
