import json
U=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U1_k5_recheck.json'))
print('n_entries', len(U['entries']))
print('keys', sorted(U['entries'][0].keys()))
for e in U['entries']:
    if e.get('state')=='ups1s' and e.get('side')=='FSR' and e.get('cell')=='e3p2':
        v=e.get('variants',{})
        print(e['model'], e['quantity'], 'base=', v.get('baseline',{}).get('status'), 'pull=', v.get('baseline',{}).get('pull'), '| filter=', v.get('filter_all',{}).get('status'), '| neff_rows=', v.get('neff_rows',{}).get('status') if v.get('neff_rows') else None)