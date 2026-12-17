import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/cond_number_trace.json'))
print(json.dumps(d.get('known_configurations'),indent=1)[:1200])
