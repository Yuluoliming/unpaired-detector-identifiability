
import json
from pathlib import Path
ROOT=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
d=json.loads((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json").read_text())
print({k:v for k,v in d.items() if k!="cells"})
for c in d["cells"][:6]:
    print({k:c[k] for k in ("ieta","ipt","w_analytic_MeV","sigma_meas_MeV","err_meas_pct","J_analytic") if k in c})
