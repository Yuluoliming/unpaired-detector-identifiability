import json
from pathlib import Path
d=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json').read_text())
print(list(d))
for reg in d['regions']:
    r=d['regions'][reg]
    print('REGION',reg, list(r))
    for k,v in r.items():
        if k!='slices':
            print(' ',k,type(v).__name__, (list(v) if isinstance(v,dict) else v) if not isinstance(v,list) else ('list',len(v)))
    sl=r.get('slices')
    if sl: print('  slice0', json.dumps(sl[0],indent=1)[:800])
