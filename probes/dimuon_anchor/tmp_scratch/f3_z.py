import json
from pathlib import Path
d=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json').read_text())
z=d['regions']['z']
print(json.dumps(z['inclusive'],indent=1))
for reg in ['jpsi']:
    for s in d['regions'][reg]['slices']:
        if abs(s['apt'][0]-40)<1e-6 and s['apt'][1]>100:
            print('JPSI HIP',s['abseta'],s['n_window'],s['fit']['sigma']*1000,s['fit']['mu'],100*s['fit']['sigma']/s['fit']['mu'])
for s in z['slices']:
    print('Z slice',s['abseta'],s['apt'],s['n_window'],s['fit']['sigma']*1000,s['fit']['mu'],100*s['fit']['sigma']/s['fit']['mu'],s['usable'])
