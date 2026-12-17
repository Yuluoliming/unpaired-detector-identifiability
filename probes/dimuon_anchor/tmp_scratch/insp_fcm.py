import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json"))
for k,v in d.items():
    if isinstance(v,dict): print(k, list(v.keys())[:12])
    else: print(k, v)
