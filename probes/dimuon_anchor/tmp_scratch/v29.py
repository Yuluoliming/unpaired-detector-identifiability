# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_prior/hist_validation.json",encoding="utf-8"))
rows=[]
for reg in d["regions"].values() if isinstance(d["regions"],dict) else []:
    pass
print(list(d.keys()))
def walk(x):
    if isinstance(x,dict):
        if "sigma_data_MeV" in x and "sigma_sim_MeV" in x and x.get("ieta",0)>=3:
            rows.append(x)
        for v in x.values(): walk(v)
    elif isinstance(x,list):
        for v in x: walk(v)
walk(d)
print("n",len(rows))
for r in rows: print(r.get("region"),r.get("ieta"),r.get("ipt"),r["sigma_sim_MeV"]/r["sigma_data_MeV"],r["sigma_data_MeV"],r["sigma_sim_MeV"])
