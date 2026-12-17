import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_decision_demo.json', encoding='utf-8'))
print('keys:', sorted(d.keys()))
for k in d:
    if k not in ('records','ranking'): print(k, '=', json.dumps(d[k], ensure_ascii=False)[:400])
print('--- records ---')
for r in d['records']:
    print(r['name'], '|', r.get('dataset'), '|', r.get('record'), '| rank', r.get('rank'), '|', r.get('verdict'))
    print('   rel', r.get('relative_pass'))

