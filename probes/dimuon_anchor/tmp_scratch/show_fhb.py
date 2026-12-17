import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json',encoding='utf-8'))
print(d.keys())
print(json.dumps({k:v for k,v in d.items() if not isinstance(v,(list,dict))},indent=1))
for k,v in d.items():
 if isinstance(v,dict): print(k,list(v.keys())[:10])
