# -*- coding: utf-8 -*-
import json
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain_seed1.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain_seed2.json"]:
    d=json.load(open(f,encoding="utf-8")); print("==",f); print(type(d), list(d.keys())[:20] if isinstance(d,dict) else len(d))
    if isinstance(d,dict):
        for k,v in d.items():
            if k!="rows": print(k, json.dumps(v,ensure_ascii=False)[:600])
