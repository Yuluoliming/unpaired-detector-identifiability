import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json',encoding='utf-8'))
print(d.keys())
print(json.dumps(d.get('selection',{}),indent=1)[:3000])
print('all20 keys',[k for k in d if 'all20' in k.lower() or k in ('all20','floor')])
