
import json
from pathlib import Path
d=json.loads(Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\results\ml\analytic_jacobian.json").read_text())
for c in d["cells"]:
    print(c["ieta"],c["ipt"],"w %.2f"%c["w_analytic_MeV"],"smeas %.2f"%c["sigma_meas_MeV"],"ratio %.3f"%(c["w_analytic_MeV"]/c["sigma_meas_MeV"]),"err %.3f"%c["err_meas_pct"])
