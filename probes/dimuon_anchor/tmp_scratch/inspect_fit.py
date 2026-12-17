import json
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json',encoding='utf-8'))
r=s['regions']['jpsi']['slices'][2]
print(list(r.keys()))
print(json.dumps(r['fit'],indent=1))
