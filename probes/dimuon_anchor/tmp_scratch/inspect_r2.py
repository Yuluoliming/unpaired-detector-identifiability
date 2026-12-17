import json
b=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json',encoding='utf-8'))
print(b.keys())
print(list(b['cells'].keys()))
for k,v in b['cells'].items():
 print(k,{r:len(x) for r,x in v.items()})
print(b['cells']['neural']['psi2s'][0])
h=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json',encoding='utf-8'))
print(h.keys()); print(h['regions'].keys()); print(h['regions']['psi2s']['rows'][0])
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json',encoding='utf-8'))
print(s.keys()); print(len(s['rows']),s['rows'][0])
