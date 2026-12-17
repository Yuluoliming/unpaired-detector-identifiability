import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_jpsi.json',encoding='utf-8'))
print(list(d.keys()))
print(list(d['cases'].keys()))
k=list(d['cases'])[0]
c=d['cases'][k]
print('case keys', list(c.keys()))
print('merged keys', list(c['merged'].keys()))
print('boot type/keys', type(c.get('bootstrap')), (list(c['bootstrap'].keys()) if isinstance(c.get('bootstrap'),dict) else None))
print('flag', c.get('flag'))
if isinstance(c.get('bootstrap'),dict):
    print(json.dumps({kk:(vv if not isinstance(vv,dict) else list(vv.keys())) for kk,vv in c['bootstrap'].items()},indent=1))