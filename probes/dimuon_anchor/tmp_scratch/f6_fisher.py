
import json, numpy as np
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json"))
cells=d["cells"]; th0=np.array(d["meta"]["theta0"]); thf=np.array(d["meta"]["theta_fitted"])
def stat(J,w,err,lab):
    Jn=np.array(J)*th0/np.array(w)[:,None]
    A=Jn/np.array(err)[:,None]
    F=A.T@A; ev=np.linalg.eigvalsh(F); P=np.linalg.pinv(F)
    print(lab,"n",len(J),"marg",[round(100*np.sqrt(max(x,0)),6) for x in np.diag(P)],"cond",round(float(np.sqrt(ev[-1]/max(ev[0],1e-300))),3),"eig",[round(float(x),6) for x in ev])
    return F
for key,Jk,wk in [("theta0","J_analytic","w_analytic_MeV"),("fitted","J_fitted","w_fitted_MeV")]:
    usable=np.array([c["usable"] for c in cells]); idx=np.where(usable)[0]
    stat([cells[i][Jk] for i in idx],[cells[i][wk] for i in idx],[cells[i]["err_meas_pct"]/100 for i in idx],key+" 19")
    tr=np.array([c["ipt"] in (1,2,3) for c in cells]); idx=np.where(usable&tr)[0]
    stat([cells[i][Jk] for i in idx],[cells[i][wk] for i in idx],[cells[i]["err_meas_pct"]/100 for i in idx],key+" 12train")
    lo=np.array([c["ipt"] in (0,1,2,3) for c in cells]); idx=np.where(usable&lo)[0]
    stat([cells[i][Jk] for i in idx],[cells[i][wk] for i in idx],[cells[i]["err_meas_pct"]/100 for i in idx],key+" 16pt<40")
print("artifact 19 theta",d["fisher_subsets"]["analytic_theta0|19_usable|measured"]["marginal_pct"])
print("artifact 19 fitted",d["fisher_subsets"]["analytic_fitted|19_usable|measured"]["marginal_pct"])
print("artifact no40 theta",d["fisher_subsets"]["analytic_theta0|no_40_200|measured"]["marginal_pct"])
print("artifact no40 fitted",d["fisher_subsets"]["analytic_fitted|no_40_200|measured"]["marginal_pct"])
