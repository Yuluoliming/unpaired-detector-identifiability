import json
k5 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json'))
v = k5['verdict']
from collections import Counter
print('inc states', Counter([i['state'] for i in v['inconsistencies']]))
print('inc sides', Counter([i['side'] for i in v['inconsistencies']]))
print('inc quantities', Counter([i['quantity'] for i in v['inconsistencies']]))
print('|pull|>=3 details:')
for i in sorted(v['inconsistencies'], key=lambda x: -abs(x['pull'])):
    print('  %-6s %-6s %-10s %-5s pull %+8.4f' % (i['state'], i['side'], i['quantity'], i['cell'], i['pull']))
print()
for st in ['jpsi','psi2s','ups1s']:
    p = k5['peaks'][st]
    print('==', st, 'status', p['status'], 'summary', json.dumps(p['summary'], ensure_ascii=False)[:400])
print('max ks per state/side/variable:')
for st, node in k5['kinematics'].items():
    for side, sn in node['sides'].items():
        rows = sn['variables'] if isinstance(sn, dict) and 'variables' in sn else None
        if rows is None:
            print(' ', st, side, list(sn.keys())[:6]); continue
        best = max(rows, key=lambda r: r['D']) if isinstance(rows, list) else None
        print(' ', st, side, 'best', json.dumps(best, ensure_ascii=False)[:200] if best else None)