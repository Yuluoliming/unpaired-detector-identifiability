
import json
from pathlib import Path
for fn in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance_19cell.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.json']:
    d=json.loads(Path(fn).read_text())
    print('===',fn, list(d.keys()))
    for k in d:
        if 'corr' in k or 'eig' in k or 'spectrum' in k or 'particip' in k:
            print(k, json.dumps(d[k],ensure_ascii=False)[:1200])
    print('summary keys?', d.get('summary'))
