import json, glob, os
p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_eval/B0__12354.json'
d=json.load(open(p, encoding='utf-8'))
e=d['evaluations']['B']
print(sorted(e.keys()))
for k in e:
    if 'event' in k.lower(): print(k, json.dumps(e[k])[:400])
print('top halves:', json.dumps(d.get('halves'))[:300])

