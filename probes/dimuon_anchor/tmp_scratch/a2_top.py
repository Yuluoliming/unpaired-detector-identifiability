import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/best_subsets.json'))
for m,v in d['m'].items():
 print('m',m,'n',v['n_subsets'])
 for t in v['top3']:
  print('  ',t['value'],'ratio',t['value_over_floor'],'nhi',t['n_highpt'],[(c['ieta'],c['ipt']) for c in t['cells']])
