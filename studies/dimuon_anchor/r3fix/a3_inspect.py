import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_normalized.json'))
for k,v in d.items():
    print(k, '=', json.dumps(v)[:300])
