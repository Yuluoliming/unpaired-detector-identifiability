import json
k6 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json'))
m = [r for r in k6['resonances'].values()]
for st in ('jpsi','psi2s','ups1s'):
    r = k6['resonances'][st]
    t = r['pooled'][0]
    print(st, 'n', r['n_events_noFSR'], r['n_events_FSR'], 'pooled_all n', t['n_pairs_noFSR'], t['n_pairs_FSR'])
print('grid', json.dumps(k6['grid'], ensure_ascii=False)[:300])