import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json',encoding='utf-8'))
for k,v in d.items():
 if k not in ('per_bin',): print(k,json.dumps(v)[:800])
