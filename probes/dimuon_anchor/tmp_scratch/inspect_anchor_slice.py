import json
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
sl=s['regions']['jpsi']['slices']
print(json.dumps(sl[0],indent=1)[:5000])
print('--- unusable ---')
for x in sl:
 if not x['usable']:
  print(json.dumps(x,indent=1)[:5000])
print('--- ups min ---')
best=None
for x in s['regions']['ups1s']['slices']:
 if x.get('usable'):
  r=x['fit']['sigma_err']/x['fit']['sigma']
  if best is None or r<best[0]: best=(r,x)
print(best[0], best[1]['abseta'],best[1]['apt'])
