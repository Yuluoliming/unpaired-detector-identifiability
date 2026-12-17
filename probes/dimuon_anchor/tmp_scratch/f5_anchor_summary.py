import json
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
for reg in ['jpsi','psi2s','ups1s']:
 sl=s['regions'][reg]['slices']
 print(reg,'n slices',len(sl),'usable',sum(1 for x in sl if x.get('usable')))
 print([(x['abseta'],x['apt'],x.get('usable'),bool(x.get('fit'))) for x in sl])
