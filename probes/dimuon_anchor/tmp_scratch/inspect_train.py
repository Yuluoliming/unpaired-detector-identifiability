import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json',encoding='utf-8'))
print(json.dumps(d['train12_slopes'],indent=1))
print('closure keys',list(d['closure']))
print(json.dumps(d['closure'],indent=1)[:1200])
