import json, numpy as np
from pathlib import Path
root=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
d=json.load(open(root/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json"))
cells=d["cells"]
th=np.array([0.0090,3.3e-4,3.0e-4,1.0e-4])
def calc(sel):
    J=np.array([c["J_analytic"] for c in cells])[sel]
    w=np.array([c["w_analytic_MeV"] for c in cells])[sel]/1000.0
    rel=np.array([c["err_meas_pct"] for c in cells])[sel]/100.0
    Jn=J*th[None,:]/w[:,None]
    W=Jn/np.sqrt(rel)[:,None]
    return np.linalg.cond(Jn), np.linalg.cond(W), Jn.shape
us=np.array([c["usable"] for c in cells],bool)
print("19",calc(us))
print("16",calc(us & (np.array([c["ipt"] for c in cells])<4)))
print("n",us.sum(), (us & (np.array([c["ipt"] for c in cells])<4)).sum())
