
import json, numpy as np
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json")); cells=d["cells"]; th0=np.array(d["meta"]["theta0"]); thf=np.array(d["meta"]["theta_fitted"])
def calc(J,w,err,normalization):
    J=np.array(J); w=np.array(w); err=np.array(err)
    if normalization=="theta0": Jn=J*th0/w[:,None]
    else: Jn=J*thf/w[:,None]
    A=Jn/err[:,None]; F=A.T@A; ev=np.linalg.eigvalsh(F); P=np.linalg.pinv(F)
    mar=100*np.sqrt(np.maximum(np.diag(P),0)); cond=100/np.sqrt(max(ev[0],1e-300))
    if normalization=="fitted": mar=mar*thf/th0
    return dict(marg=[float(x) for x in mar],cond=float(np.sqrt(ev[-1]/max(ev[0],1e-300))),eig=[float(x) for x in ev],worst_rel=float(cond))
for name,mask in [("19",np.array([c["usable"] for c in cells])),("12",np.array([c["usable"] and c["ipt"] in (1,2,3) for c in cells])),("16",np.array([c["usable"] and c["ipt"] in (0,1,2,3) for c in cells]))]:
    idx=np.where(mask)[0]
    for label,Jk,wk in [("theta0","J_analytic","w_analytic_MeV"),("fitted","J_fitted","w_fitted_MeV")]:
        norm="theta0" if label=="theta0" else "theta0"
        r=calc([cells[i][Jk] for i in idx],[cells[i][wk] for i in idx],[cells[i]["err_meas_pct"]/100 for i in idx],norm)
        print(name,label,"n",len(idx),"marg_theta0norm",[round(x,6) for x in r["marg"]],"cond",round(r["cond"],3))
        if label=="fitted":
            r2=calc([cells[i][Jk] for i in idx],[cells[i][wk] for i in idx],[cells[i]["err_meas_pct"]/100 for i in idx],"fitted")
            print("  fitted local elasticity pct-of-theta0",[round(x,6) for x in r2["marg"]],"cond",round(r2["cond"],3))
