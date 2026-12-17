import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_history_v26_history.json',encoding='utf-8'))
print(type(d), list(d)[:15])
print(json.dumps(d,indent=1)[:2500])
