import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ensemble_bias.json'))
print(list(d.keys()))
for k,v in d.items():
 if isinstance(v,list): print(k,len(v),v[:2])
 elif isinstance(v,dict): print(k,list(v.keys())[:15])
 else: print(k,v)
