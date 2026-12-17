import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json',encoding='utf-8'))
print(json.dumps(d['out_of_sample'],indent=1)); print(json.dumps(d['regions']['psi2s'][0],indent=1)); print(len(d['regions']['psi2s']),len(d['regions']['ups1s']))
