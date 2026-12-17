import json
p='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'; d=json.load(open(p))
print(list(d.keys()))
for k,v in d.items():
    if isinstance(v,dict):
        print(k, list(v.keys())[:20])
    elif isinstance(v,list):
        print(k, 'list', len(v), v[:3])
    else: print(k,v)
