
import json,numpy as np
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json")); cells=d["cells"]; th0=np.array(d["meta"]["theta0"])
mask=np.array([c["usable"] for c in cells])
J=np.array([c["J_analytic"] for c in cells]); w=np.array([c["w_analytic_MeV"] for c in cells]); err=np.array([c["err_meas_pct"]/100 for c in cells])
Jn=J*th0/w[:,None]; A=Jn/err[:,None]; F=A.T@A; ev=np.linalg.eigvalsh(F); P=np.linalg.pinv(F)
print("marg",[100*np.sqrt(max(x,0)) for x in np.diag(P)])
print("w",w[mask]); print("err",err[mask]); print("J0",J[mask][0]); print("Jn0",Jn[mask][0])
print("artifact",d["fisher_subsets"]["analytic_theta0|19_usable|measured"]["marginal_pct"])
print("w key exists", "w_analytic_MeV" in cells[0], list(cells[0])[:20])
