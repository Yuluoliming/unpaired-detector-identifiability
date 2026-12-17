
import json
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
print('top:', list(a.keys()))
print('selection keys:', list(a['selection'].keys())[:12])
k=list(a['selection'].keys())[0]
print('sample entry', k, json.dumps(a['selection'][k], indent=1)[:600])
print('all20:', json.dumps(a['all20'], indent=1)[:400])
print('fisher_subsets sample:', list(a['fisher_subsets'].keys())[:6])
