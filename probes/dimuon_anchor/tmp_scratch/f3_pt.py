import json
from pathlib import Path
for f in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_summary.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z.json']:
    print('===',f)
    p=Path(f)
    if not p.exists(): print('MISSING'); continue
    d=json.loads(p.read_text())
    print(list(d)); print(json.dumps(d,indent=1)[:3000])
