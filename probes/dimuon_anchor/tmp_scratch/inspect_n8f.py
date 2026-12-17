# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_summary.json",encoding="utf-8"))
for k,v in d["arms"].items():
    o=v.get("overall",{})
    print(k,"n",o.get("n_bins"),"pass",o.get("n_pass"),"median",o.get("median_ratio"),"frac",o.get("pass_fraction"))
