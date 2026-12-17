import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json',encoding='utf-8'))
a=d['all20']['analytic_theta0']
print(a.keys())
for k,v in a.items(): print(k,type(v),json.dumps(v)[:800])
