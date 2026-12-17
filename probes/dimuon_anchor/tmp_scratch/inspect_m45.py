import json
for p in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/numeric_jacobian_fixed.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_fisher_analytic.json']:
 d=json.load(open(p,encoding='utf-8')); print('##',p,d.keys())
 print(json.dumps(d,indent=1)[:3500])
