import json
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
rows=[]
for x in s['regions']['ups1s']['slices']:
 if x.get('usable'):
  rows.append((x['fit'].get('rel_sigma'), x['fit']['sigma_err']/x['fit']['sigma'], x['abseta'],x['apt'],x['fit']['sigma'],x['fit']['sigma_err']))
for r in sorted(rows): print(r)
