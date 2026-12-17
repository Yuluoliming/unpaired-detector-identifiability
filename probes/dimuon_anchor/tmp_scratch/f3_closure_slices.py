import json
from pathlib import Path
d=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json').read_text())
for reg in ['jpsi','psi2s','ups1s']:
    rows=d['regions'][reg]['rows']
    print(reg,len(rows),[(r['ieta'],r['ipt']) for r in rows])
