import json
from pathlib import Path
for f in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json']:
    d=json.loads(Path(f).read_text())
    print('FILE',f, list(d))
    print(json.dumps(d,indent=1)[:3000])
    print('---')
