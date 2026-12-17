import json,glob,os
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
print('jpsi closure cells:', [(r['ieta'],r['ipt'],r['n_data']) for r in d['rows'] if r['region']=='jpsi'])
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
print('analytic keys', list(a.keys()))
print('cells', a.get('cells'))
print('fisher_subsets', list(a.get('fisher_subsets',{}).keys()))
print('comparison', a.get('comparison'))
