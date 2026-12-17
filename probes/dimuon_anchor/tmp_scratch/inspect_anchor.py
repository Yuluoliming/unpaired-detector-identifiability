import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
sl=d['regions']['jpsi']['slices']
print('n',len(sl))
print(json.dumps(sl[0],indent=1)[:3000])
print('unusable')
for x in sl:
    if not x.get('usable'):
        print(json.dumps(x,indent=1)[:4000])
