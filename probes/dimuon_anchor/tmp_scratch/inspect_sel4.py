import json
p=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/selection_recheck.json'))
print(json.dumps(p['meta'],indent=1))
