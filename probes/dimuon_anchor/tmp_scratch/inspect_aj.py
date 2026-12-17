
import json, numpy as np
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
d=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json").read_text(encoding="utf-8"))
cells=d["cells"]
# inspect keys
print(list(cells[0].keys()))
print(cells[0].get("ieta"),cells[0].get("ipt"),cells[0].get("J_analytic"),cells[0].get("sigma_meas_MeV"),cells[0].get("err_meas_pct"),cells[0].get("w_analytic_MeV"))
