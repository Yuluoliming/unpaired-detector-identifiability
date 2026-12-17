import json
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.v1.json'))['meta']
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.json'))['meta']
for k in sorted(set(a)|set(b)):
    if a.get(k)!=b.get(k): print(k, repr(a.get(k)), '->', repr(b.get(k)))
