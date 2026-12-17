import json,os
for p in ['v26_meanlim','v26_seed1','v26_seed2','v29_seed1','v29_seed2','v30_seed4']:
 f=f'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{p}/hist_validation.json'
 if os.path.exists(f):
  d=json.load(open(f,encoding='utf-8')); print(p,d['overall_primary']['n_pass'])
 else: print(p,'MISSING')
