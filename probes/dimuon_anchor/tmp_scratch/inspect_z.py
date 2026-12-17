# -*- coding: utf-8 -*-
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json',encoding='utf-8'))
print(type(d),list(d.keys())[:20] if isinstance(d,dict) else len(d))
s=d.get('slices') if isinstance(d,dict) else d
print(type(s), len(s))
for rec in s:
    if rec.get('region')=='z' and rec.get('fit'):
        print({k:rec[k] for k in rec if k not in ('fit',)})
        print('FIT',json.dumps(rec['fit'])[:500])
        break
# also list z mus
mus=[(r.get('ieta'),r.get('ipt'),r.get('fit',{}).get('mu')) for r in s if r.get('region')=='z']
print('ZMUS',mus[:10])
