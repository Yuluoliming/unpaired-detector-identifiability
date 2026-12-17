import json
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
for reg in ['jpsi','ups1s']:
    print('##',reg, s['regions'][reg].keys())
    sl=s['regions'][reg]['slices']
    print('n slices',len(sl))
    for x in sl[:2]:
        print(json.dumps(x,indent=1)[:2500])
    if reg=='jpsi':
        print('usable',sum(1 for x in sl if x.get('usable')))
        print('rel_sigma',[(x['abseta'],x['apt'],x.get('rel_sigma'),x.get('usable')) for x in sl])
print('\n## hist')
h=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json'))
print(h['overall_primary'])
for reg,rr in h['regions'].items():
    print(reg, rr.keys(), len(rr.get('rows',[])))
    print(json.dumps(rr['rows'][0],indent=1)[:1800])
    break
print('\n## same')
q=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
print(json.dumps(q['rows'][0],indent=1)[:1800])
print('closure',json.dumps(q['closure'],indent=1)[:1000])
