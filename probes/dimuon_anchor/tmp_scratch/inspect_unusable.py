import json
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
sl=s['regions']['jpsi']['slices']
for x in sl:
    if not x['usable']:
        print(json.dumps(x,indent=1))
print('gamma',[(x['fit'].get('gamma'),x['usable']) for x in sl[:5]])
print('min ups usable rel_sigma', min((x['fit']['rel_sigma'],x['abseta'],x['apt']) for x in s['regions']['ups1s']['slices'] if x['usable']))
print('cm file',open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_bound.json').read()[:1000])
