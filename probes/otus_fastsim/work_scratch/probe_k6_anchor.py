import json
k6 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json'))
r = k6['resonances']['jpsi']
rows = []
for c in r['cells']:
    ar = c.get('anchor_ratio')
    if not ar: continue
    s = json.dumps(ar, ensure_ascii=False)
    rows.append((c['label'], c['status'], s[:300]))
print('n cells with anchor_ratio', len(rows))
for x in rows[:3]: print(x)

def getmax(field, model):
    best = None
    for c in r['cells']:
        ar = c.get('anchor_ratio') or {}
        node = ar.get(field) or {}
        m = node.get(model) or {}
        v = m.get('value') if isinstance(m, dict) else None
        if v is not None and (best is None or abs(v) > abs(best[0])):
            best = (v, c['label'], c['status'], node.get('reason') if isinstance(node, dict) else None)
    return best
for field in ['ratio_mu','ratio_sigma']:
    for model in ['modelA','modelB']:
        print(field, model, getmax(field, model))
print('=== K5 verdict')
k5 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json'))
v = k5['verdict']
print('kinematics_max_ks', json.dumps(v['kinematics_max_ks'], ensure_ascii=False))
print('peaks_max_abs_pull', json.dumps(v['peaks_max_abs_pull'], ensure_ascii=False))
print('n_peaks_abs_pull_ge_3', v['n_peaks_abs_pull_ge_3'], 'consistent', v['consistent'])
inc = v['inconsistencies']
print('n inconsistencies', len(inc)); print('first', json.dumps(inc[0], ensure_ascii=False))
from collections import Counter
print(Counter([i.get('state') for i in inc]))
print(Counter([i.get('category') for i in inc]))