# -*- coding: utf-8 -*-
import json, numpy as np
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",encoding="utf-8"))
ins=[]; out=[]
for reg in ("jpsi","psi2s","ups1s"):
    for r in d["regions"][reg]["rows"]:
        rat=r["sigma_sim_MeV"]/r["sigma_data_MeV"]
        if reg=="jpsi" and r["ipt"]>=1: ins.append(rat)
        else: out.append(rat)
print("in",len(ins),np.median(ins))
print("out",len(out),np.median(out))
print("jpsi ipt0",[r["sigma_sim_MeV"]/r["sigma_data_MeV"] for r in d["regions"]["jpsi"]["rows"] if r["ipt"]==0])
print("psi2s med",np.median([r["sigma_sim_MeV"]/r["sigma_data_MeV"] for r in d["regions"]["psi2s"]["rows"]]))
print("ups med",np.median([r["sigma_sim_MeV"]/r["sigma_data_MeV"] for r in d["regions"]["ups1s"]["rows"]]))
