import json
p='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q8_primary_endpoint.json'
d=json.load(open(p,encoding='utf-8'))
print(json.dumps(d,indent=1)[:4000])
