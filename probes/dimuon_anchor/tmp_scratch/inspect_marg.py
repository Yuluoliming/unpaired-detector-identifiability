import json,yaml
nj=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/numeric_jacobian_fixed.json',encoding='utf-8'))
aj=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json',encoding='utf-8'))
print('marg keys',list(nj['marginal_pct']))
print('numeric',nj['marginal_pct'])
fs=aj['fisher_subsets']
print('fisher keys sample',[k for k in fs if '19_usable' in k])
for k in fs:
 if '19_usable' in k and 'measured' in k: print(k, fs[k].get('marginal_pct'))
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
qs=d['quantities']
for k,v in qs.items():
 if 'marginal' in k: print('Q',k,v.get('value'),v.get('expr'),str(v.get('source'))[:130])
