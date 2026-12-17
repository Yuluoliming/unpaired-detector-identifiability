# -*- coding: utf-8 -*-
"""Append a traceability supplement to verify/T8a-r/V1_k5_bootstrap.json
(report-only; does not change any computed number)."""
import json, os, statistics

P = r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json'
J = json.load(open(P, encoding='utf-8'))

def ge3_set(v):
    s = set()
    for e in J['variants'][v]['entries']:
        if e.get('status') == 'measured' and abs(e['pull']) >= 3.0:
            s.add((e['state'], e['side'], e['cell'], e['model'], e['quantity']))
    return s

o = ge3_set('original'); f = ge3_set('filter_only'); b = ge3_set('both')
em = {(e['state'], e['side'], e['cell'], e['model'], e['quantity']): e
      for e in J['variants']['both']['entries']}
lost = [list(x) for x in sorted(o) if em[x].get('status') != 'measured']
dropped = [list(x) for x in sorted(o & set(em))
           if em[x].get('status') == 'measured' and abs(em[x]['pull']) < 3.0]

ratios = {'mu': [], 'sigma': []}
for e in J['variants']['both']['entries']:
    if e.get('status') == 'measured':
        ratios[e['quantity']].append(e['err_bias_used'] / e['err_bias'])
ratio_stats = {}
for k, arr in ratios.items():
    ratio_stats[k] = {"n": len(arr), "median": statistics.median(arr),
                      "min": min(arr), "max": max(arr)}

low = []; zero = []
for c in J['bootstrap']['cells']:
    s = c.get('summary') or {}
    for m, d in s.items():
        if not d:
            continue
        nv = d.get('n_valid')
        item = {'state': c['state'], 'side': c['side'], 'cell': c['cell'],
                'model': m, 'n_valid': nv,
                'n_degenerate': d.get('n_degenerate'),
                'n_invalid': d.get('n_invalid'),
                'reps_used': c.get('reps_used')}
        if nv == 0:
            zero.append(item)
        elif nv is not None and nv < 150:
            low.append(item)

J['supplement'] = {
    'note': 'descriptive summary appended by the U1/V1 executor after the driver run; no computed value in variants/sensitivity/headline/reproduction was modified',
    'bootstrap_quality': {
        'n_model_cells': sum(1 for c in J['bootstrap']['cells'] for m, d in (c.get('summary') or {}).items() if d),
        'n_valid_lt_150': low,
        'n_valid_zero': zero,
        'n_reps_used_counts': {str(r): sum(1 for c in J['bootstrap']['cells'] if c.get('reps_used') == r) for r in (100, 200)},
        'ratio_bootstrap_over_fit_error': ratio_stats,
    },
    'ge3_set_comparison': {
        'n_ge3': {'original': len(o), 'filter_only': len(f), 'both': len(b)},
        'original_and_both': len(o & b),
        'original_ge3_still_ge3_both': [list(x) for x in sorted(o & b)],
        'both_ge3_not_ge3_in_original': len(b - o),
        'both_ge3_new_entries': [list(x) for x in sorted(b - o)],
        'original_ge3_unmeasured_both': lost,
        'original_ge3_dropped_below_3_by_bootstrap_error': len(dropped),
        'original_ge3_dropped_entries': dropped,
    },
}
J['notes'].append('bootstrap quality caveat: low-statistics cells produce degenerate resamples; 6 model-cells of psi2s p3 cells have n_valid=0 but those cells are unmeasurable under the storage-cut conventions; the worst measured-convention model-cells are ups1s/noFSR/e3p1 modelA n_valid=60, ups1s/noFSR/e3p2 modelA 60/modelB 92, ups1s/FSR/e3p2 modelA 60/modelB 89 (all 100-rep fallbacks). See supplement.bootstrap_quality.')
with open(P, 'w', encoding='utf-8') as fh:
    json.dump(J, fh, indent=2, allow_nan=False)
print('patched', P, os.path.getsize(P), 'bytes')
print('supplement n_valid_lt_150', len(low), 'zero', len(zero), 'ratios', ratio_stats)