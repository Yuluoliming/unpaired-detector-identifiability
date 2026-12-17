import json
from pathlib import Path
for f in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_table1.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_retrain.json']:
    print('===',f)
    d=json.loads(Path(f).read_text())
    print(list(d))
    print(json.dumps(d,indent=1)[:3500])
