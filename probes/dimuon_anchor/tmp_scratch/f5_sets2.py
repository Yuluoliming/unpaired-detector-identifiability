import json
for p in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/binning_sensitivity.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance_19cell.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/selection_recheck.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json']:
 print('###',p)
 d=json.load(open(p))
 print('keys',list(d.keys()))
 for k,v in d.items():
  if isinstance(v,list): print(k,'list',len(v),v[:2])
  elif isinstance(v,dict): print(k,'dict',list(v.keys())[:12])
  else: print(k,v)
