import json
k6 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json'))
r = k6['resonances']['jpsi']
for field in ['ratio_mu','ratio_sigma']:
    for model in ['modelA','modelB']:
        best = None
        n = 0
        for c in r['cells']:
            ar = c.get('anchor_ratio') or {}
            if not ar.get('usable'): continue
            v = (ar.get(field) or {}).get(model)
            if v is None: continue
            n += 1
            if best is None or abs(v) > abs(best[0]): best = (v, c['label'], c['status'])
        print(field, model, 'n_usable_vals', n, 'max', best)
print('unusable cells:', [(c['label'], (c.get('anchor_ratio') or {}).get('reason')) for c in r['cells'] if not (c.get('anchor_ratio') or {}).get('usable')])