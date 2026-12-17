
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y6_estimators.json'))
j=d['resonances']['jpsi']
print('keys', list(j.keys()))
for k in ('summary','estimates','result','table','quantities','S_FSR','S_res'):
    if k in j:
        print('==',k)
        print(json.dumps(j[k], ensure_ascii=False)[:2000])
