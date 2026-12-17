import json, numpy as np
m=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V6_embed.json',encoding='utf-8'))
print(json.dumps({k:(list(v.keys()) if isinstance(v,dict) else v) for k,v in m.items()},indent=1)[:1200])
for r in ['jpsi','psi2s','ups1s','z']:
    d=m['regions'][r]
    print('==',r, list(d.keys()))
    print(json.dumps({k:v for k,v in d.items() if not isinstance(v,dict)},indent=1)[:600])