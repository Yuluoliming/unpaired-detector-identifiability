
import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y7_uncorrected.json',encoding='utf-8'))
print(list(d.keys()))
print(json.dumps(d.get('settings',{}),ensure_ascii=False)[:800])
res=d['resonances']
for k,v in res.items():
    print('==',k, list(v.keys()))
    m=v.get('merged') or v.get('M0')
    print(json.dumps(m,ensure_ascii=False)[:900])
