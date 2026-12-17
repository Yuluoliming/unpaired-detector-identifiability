# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain_multiseed.json",encoding="utf-8"))
for r in d["rows"]:
    print(r["sigma_phi_injected"],"a",r["a_median"],r["a_range"],"b",r["b_median"],r["b_range"],"c",r["c_median"],r["c_range"])
