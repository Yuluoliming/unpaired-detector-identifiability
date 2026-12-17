import json, statistics
k6 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json'))
k5 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json'))
print('K6 status', k6['status'], 'timing', k6['timing_s'], 'variant', k6['variant'])
for st, r in k6['resonances'].items():
    print('==', st, 'n_ev', r['n_events_noFSR'], r['n_events_FSR'])
    print('  batch keys', list(r['batches'].keys()))
    st_counts = {}
    for c in r['cells']:
        st_counts[c['status']] = st_counts.get(c['status'],0)+1
    print('  cell status', st_counts)
    # keys of a cell
    c0 = r['cells'][0]
    print('  cell keys', list(c0.keys()))
    for model in ['A','B']:
        vals_mu = [c['delta']['mu'][model]['value'] for c in r['cells'] if c['delta'] and c['delta'].get('mu',{}).get(model,{}).get('value') is not None]
        vals_sg = [c['delta']['sigma'][model]['value'] for c in r['cells'] if c['delta'] and c['delta'].get('sigma',{}).get(model,{}).get('value') is not None]
        print('  model', model, 'n_mu', len(vals_mu), 'range', (min(vals_mu), max(vals_mu)) if vals_mu else None, 'n_sg', len(vals_sg), 'range', (min(vals_sg), max(vals_sg)) if vals_sg else None)
    print('  pooled keys', list(r.get('pooled', {}).keys())[:12])
print('=== K5 verdict'); print(json.dumps(k5['verdict'], ensure_ascii=False, indent=1)[:2000])