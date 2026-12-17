
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y6_estimators.json'))
print('status', d.get('status'))
for reg,v in d['resonances'].items():
    print('==', reg)
    print(json.dumps({k:v[k] for k in v if k not in ('cells','inputs')}, ensure_ascii=False)[:1500])
    print()
print('y4_closure', json.dumps(d.get('y4_closure'))[:600])
