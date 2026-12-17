import json
h=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json'))
print('hist keys',list(h.keys()))
print('overall',h.get('overall'))
print('regions keys',list(h['regions'].keys()))
for r in ['jpsi','psi2s','ups1s']:
    print(r, h['regions'][r].get('n_pass'), len(h['regions'][r].get('rows',[])))
print(json.dumps(h['regions']['jpsi']['rows'][0],indent=1))
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
print('same keys',list(s.keys()))
print(json.dumps(s['rows'][0],indent=1))
print('closure',json.dumps(s.get('closure'),indent=1)[:1000])
print('closure_by_region',json.dumps(s.get('closure_by_region'),indent=1)[:1500])
