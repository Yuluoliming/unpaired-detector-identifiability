
import json
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
p=R/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/fisher_norm_result.json"
print(p.exists())
if p.exists():
    d=json.loads(p.read_text(encoding="utf-8"))
    print(json.dumps(d,indent=1)[:6000])
