# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",encoding="utf-8"))
for r in d["regions"]["ups1s"]["rows"]:
    print(r["ieta"],r["ipt"],round(r["sigma_sim_MeV"]/r["sigma_data_MeV"],4),round(r["sigma_sim_MeV"],1),round(r["sigma_data_MeV"],1))
print("-- same estimator rows")
e=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json",encoding="utf-8"))
for r in e["rows"]:
    if r["region"]=="ups1s":
        print(r["ieta"],r["ipt"],round(r["ratio_fit_fit"],4),round(r["ratio_soft_fit"],4))
