import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
print(list(d.keys())[:10])
c=d['cells']
print(type(c),len(c))
print(json.dumps(c[0],indent=1)[:1800])
print('usable',sum(1 for x in c if x.get('usable')))
