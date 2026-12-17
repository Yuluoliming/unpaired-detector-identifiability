# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json",encoding="utf-8"))
for r in d["rows"]:
    if r["region"]=="ups1s" and r["ieta"]==3 and r["ipt"]==2:
        print(json.dumps(r,indent=1))
print("rows ups")
for r in d["rows"]:
    if r["region"]=="ups1s":
        print(r["ieta"],r["ipt"],"n",r["n_kin"],"ratio_ff",round(r["ratio_fit_fit"],4),"sf",round(r["ratio_soft_fit"],4),"sdf",round(r["sigma_data_fit_MeV"],2),"sss",round(r["sigma_sim_soft_MeV"],2),"ssf",round(r["sigma_sim_fit_MeV"],2))
