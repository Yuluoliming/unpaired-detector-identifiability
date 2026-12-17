
import json, numpy as np
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
d=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json").read_text(encoding="utf-8"))
cells=[c for c in d["cells"] if c.get("usable")]
theta0=np.array([0.009,3.3e-4,3.0e-4,1.0e-4])
# read fisher_norm_result v for 19|w_model
fn=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/fisher_norm_result.json").read_text(encoding="utf-8"))
for key in ["19|w_model","19|sigma_data"]:
    norm="w_analytic" if key.endswith("w_model") else "sigma_meas"
    v=np.array(fn[key]["v"])
    contrib=[]
    for c in cells:
        J=np.array(c["J_analytic"],float)
        w=c["w_analytic_MeV"] if norm=="w_analytic" else c["sigma_meas_MeV"]
        jn=J*theta0/w
        err=c["err_meas_pct"]/100.0
        contrib.append(float((jn@v)**2/err**2))
    contrib=np.array(contrib); shares=contrib/contrib.sum()
    print("=== ",key,"v",v)
    for c,s in zip(cells,shares):
        if s>0.01: print(c["ieta"],c["ipt"],round(float(s)*100,2))
    print("highpt",sum(float(s) for c,s in zip(cells,shares) if c["ipt"]==4)*100)
