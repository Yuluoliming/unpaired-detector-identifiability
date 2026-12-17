# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json",encoding="utf-8"))
z=d["regions"]["z"]["slices"]
for s in z: print({k:s.get(k) for k in ["ieta","ipt","abseta","apt","n_window","usable"]})
d2=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",encoding="utf-8"))
for k in ["0,4","1,4","2,4","3,4"]:
    c=d2["comparisons"].get(k) or {}
    print(k,{kk:c.get(kk) for kk in ["n_data","sigma_data","mu_data"]})
