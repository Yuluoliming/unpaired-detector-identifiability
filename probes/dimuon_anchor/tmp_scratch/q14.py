import json
p='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q14_covariance.json'
d=json.load(open(p,encoding='utf-8'))
print(d.keys())
b=d.get('bootstrap_2sigma_count')
print(type(b),json.dumps(b,indent=1)[:1500] if b is not None else None)
