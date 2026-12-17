
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y6_estimators.json'))
for reg in ('jpsi','psi2s','ups','z'):
    b=d['resonances'][reg]
    print('====', reg)
    print('sensitivity:', json.dumps(b['sensitivity'], ensure_ascii=False)[:1800])
    print('data_stat:', json.dumps(b['data_stat'], ensure_ascii=False)[:700])
    print('windowed:', json.dumps(b.get('windowed_comparison'), ensure_ascii=False)[:600])
    print()
