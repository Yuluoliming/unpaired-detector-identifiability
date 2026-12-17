import json
k5 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json'))
for st in ('jpsi','psi2s','ups1s'):
    node = k5['peaks'][st]
    print('==', st, list(node.keys())[:8])
    pk = node.get('peaks') or node.get('entries') or node.get('table')
    if pk is None:
        print({k: type(v).__name__ for k,v in node.items()})
        continue
    bad = [e for e in pk if abs(e.get('pull', e.get('value', 0) or 0)) >= 3]
    print('n', len(pk), 'bad', len(bad))
    for e in bad:
        print('  ', {k: e[k] for k in list(e)[:8]})