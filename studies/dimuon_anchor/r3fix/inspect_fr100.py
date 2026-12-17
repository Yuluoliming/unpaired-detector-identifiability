
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_seed40_100.json"))
print(list(d.keys()))
for k in list(d.keys()):
    v=d[k]
    if isinstance(v,list) and v and isinstance(v[0],dict):
        print(k, "list", len(v)); print(json.dumps(v[0])[:600])
    elif isinstance(v,dict):
        print(k, "dict", list(v.keys())[:10])
