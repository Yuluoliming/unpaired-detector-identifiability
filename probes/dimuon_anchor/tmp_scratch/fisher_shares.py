
import json, numpy as np
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
d=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json").read_text(encoding="utf-8"))
cells=[c for c in d["cells"] if c.get("usable")]
# 19 usable includes (0,4),(1,4),(2,4)? check
print("usable",len(cells),[(c["ieta"],c["ipt"]) for c in cells])
theta0=np.array([0.009,3.3e-4,3.0e-4,1.0e-4])
for norm in ["w_analytic","sigma_meas"]:
    rows=[]; errs=[]
    for c in cells:
        J=np.array(c["J_analytic"],float)
        w=c["w_analytic_MeV"] if norm=="w_analytic" else c["sigma_meas_MeV"]
        rows.append(J*theta0/w)
        errs.append(c["err_meas_pct"]/100.0)
    Jn=np.array(rows); err=np.array(errs)
    F=Jn.T@(Jn/err[:,None]**2)
    ev,evec=np.linalg.eigh(F)
    v=evec[:,0]
    lam=ev[0]
    contrib=(Jn@v)**2/err**2
    shares=contrib/contrib.sum()
    print("=== ",norm,"lambda",lam,"marg",np.sqrt(np.diag(np.linalg.inv(F)))*100)
    for c,s in zip(cells,shares):
        if s>0.01: print(c["ieta"],c["ipt"],round(float(s)*100,2))
    print("highpt",sum(float(s) for c,s in zip(cells,shares) if c["ipt"]==4)*100)
