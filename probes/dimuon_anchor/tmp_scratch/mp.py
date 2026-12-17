import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z.json',encoding='utf-8'))
print(d.keys())
for k,v in d.items():
 if isinstance(v,list) and v and isinstance(v[0],dict):
  print('##',k, v[0].keys())
  for r in v:
   if 'z_weighted_sigma_MeV' in r:
    print(r.get('region'),r.get('z_weighted_sigma_MeV'),r.get('z_raw_sigma_MeV'))
