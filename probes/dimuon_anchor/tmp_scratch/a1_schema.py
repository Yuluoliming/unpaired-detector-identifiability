import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json'))
print(list(d.keys()))
print(json.dumps(d['premise'],indent=1))
print(json.dumps(d['fisher6_fitted'],indent=1)[:1200])
print(json.dumps(d['fixed_total'],indent=1))
print(json.dumps(d['profile'],indent=1)[:1000])
