# -*- coding: utf-8 -*-
import json
for f in ["z_prior_resolution","z_lineshape_closure","matched_pt_jpsi_z","z_smearing_scan","zprior_summary","z_ablation"]:
    d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/"+f+".json",encoding="utf-8")); print("==",f); print(json.dumps(d,ensure_ascii=False)[:1800])
