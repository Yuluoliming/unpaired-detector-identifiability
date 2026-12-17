import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_decision_demo.json', encoding='utf-8'))
for r in d['models']:
    if 'sim12353' in r.get('dataset','') and r['name'] in ('B0e','B0phi','B0'):
        c5=r.get('c5') or {}
        print(r['name'], 'c5 pass=', c5.get('pass'))
        for rec,v in (c5.get('per_record') or {}).items():
            print('  ', rec, v['pass'], v['checks'])

