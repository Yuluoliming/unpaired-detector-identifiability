
import json,numpy as np
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
d=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.json").read_text())
print(list(d.keys()))
for k in ["common_mode","covariance","pass_distribution"]:
    print(k,json.dumps(d.get(k),indent=1)[:1800])
