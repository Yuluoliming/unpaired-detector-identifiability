import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json',encoding='utf-8'))
print(list(d))
for k in ['args','config','meta','wall_s','steps','n_pairs','tag','truth_source','regions']:
 if k in d: print(k,json.dumps(d[k],indent=1)[:2000])
