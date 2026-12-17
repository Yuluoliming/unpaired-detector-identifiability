import json
p=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/selection_recheck.json'))
for k in ['configs','reproduction','verdict']:
    print('---',k); print(json.dumps(p[k],indent=1))
