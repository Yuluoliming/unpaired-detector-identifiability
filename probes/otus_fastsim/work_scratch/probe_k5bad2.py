import json
k5 = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json'))
for st in ('jpsi','psi2s','ups1s'):
    node = k5['peaks'][st]
    print('=====', st, 'summary', json.dumps(node['summary'], ensure_ascii=False)[:600])
    for side, sn in node['sides'].items():
        print(' side', side, 'keys', list(sn)[:6])
        for cell, c in sn.items():
            if isinstance(c, dict):
                print('   cell', cell, {k: (round(v,4) if isinstance(v,float) else v) for k,v in list(c.items())[:6]})
        break
    break