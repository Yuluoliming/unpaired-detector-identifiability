
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/L8_fsroff_world.json'))
s=d['states']['jpsi']
print('difference:', json.dumps(s['difference'], ensure_ascii=False)[:1200])
print('validation:', json.dumps(s['validation'], ensure_ascii=False)[:800])
print('arms keys:', {k:type(v).__name__ for k,v in s['arms'].items()})
for k,v in s['arms'].items():
    if isinstance(v,dict):
        print(k, {kk:(round(vv,4) if isinstance(vv,float) else vv) for kk,vv in v.items() if not isinstance(vv,(dict,list))})
print('output:', json.dumps(d['output'], ensure_ascii=False)[:400])
