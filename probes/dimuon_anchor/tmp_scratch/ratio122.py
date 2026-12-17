# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json",encoding="utf-8"))
for num,den in [("closure_fit_MeV","train_soft_MeV"),("closure_soft_MeV","train_soft_MeV"),("closure_fit_MeV","anchor_MeV"),("closure_soft_MeV","anchor_MeV")]:
    r=[x[num]/x[den] for x in d["train12_rows"]]
    print(num,den,min(r),max(r))
# maybe closure_fit/train_meas
r=[x["closure_fit_MeV"]/x["train_meas_MeV"] for x in d["train12_rows"]]
print("fit/meas",min(r),max(r))
