
import json
from pathlib import Path
d=json.loads(Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\results\ml\analytic_jacobian.json").read_text())
for c in d["cells"]:
    print(c["ieta"],c["ipt"],"w0 %.2f"%c["w_analytic_MeV"],"wfit %.2f"%c["w_fitted_MeV"],"smeas %.2f"%c["sigma_meas_MeV"])
