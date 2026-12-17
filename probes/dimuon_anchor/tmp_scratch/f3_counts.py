import json
from pathlib import Path
d=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json').read_text())
for reg in ['jpsi','psi2s','ups1s','ups2s','z']:
    ss=d['regions'][reg]['slices']
    print(reg,len(ss),[(s['abseta'],s['apt'],s['usable']) for s in ss])
