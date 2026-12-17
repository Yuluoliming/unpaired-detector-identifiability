
import json
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
d=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance_19cell.json").read_text(encoding="utf-8"))
print(json.dumps(d["common_mode"],indent=1))
print(json.dumps(d["pass_distribution"],indent=1))
print(json.dumps(d["fisher_projection"],indent=1))
print("cells",[c["ieta"] for c in d["cells"]],[c["ipt"] for c in d["cells"]])
