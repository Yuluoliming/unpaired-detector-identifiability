
import json
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_highpt_seed40/summary.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance_19cell.json"]:
    print("=== ",f)
    d=json.loads((R/f).read_text(encoding="utf-8"))
    print("keys",list(d.keys()))
    print(json.dumps({k:v for k,v in d.items() if k not in ("cells","matrix","correlation","eigenvectors","pass_per_seed","highpt_seed_scatter")},indent=1)[:4000])
    if "highpt_seed_scatter" in d: print("highpt",json.dumps(d["highpt_seed_scatter"],indent=1)[:1500])
