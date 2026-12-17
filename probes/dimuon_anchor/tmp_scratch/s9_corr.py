
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance_19cell.json'))
cs=d['corr_spectrum']
for k,v in cs.items():
    if isinstance(v,list):
        print(k, len(v), v[:6])
    else:
        print(k, v)
print('n cells',len(d['cells']))
