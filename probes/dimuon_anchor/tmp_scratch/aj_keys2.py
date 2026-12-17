import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json',encoding='utf-8'))
for k,v in d['selection'].items():
 if 'analytic' in k: print(k, 'best',v.get('best'),'median',v.get('median'),'k',v.get('k'))
print('all20 keys:',d['all20'].keys())
for k,v in d['all20'].items(): print(k,type(v),str(v)[:300])
