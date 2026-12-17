
import json, numpy as np
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json")); cells=d["cells"]; th0=np.array(d["meta"]["theta0"])
def block(J,w,err,mask):
 idx=np.where(mask)[0]; J=np.array([cells[i][J] for i in idx]); w=np.array([cells[i][w] for i in idx]); err=np.array([cells[i]["err_meas_pct"]/100 for i in idx])
 Jn=J*th0/w[:,None]; A=Jn/err[:,None]; F=A.T@A; ev=np.linalg.eigvalsh(F); P=np.linalg.pinv(F)
 print("n",len(idx),"marg",[round(float(100*np.sqrt(max(x,0))),3) for x in np.diag(P)],"cond",[round(float(100/np.sqrt(max(x,1e-300))),3) for x in np.diag(F)],"eig",[round(float(x),8) for x in ev])
for name,mask in [("19",np.array([c["usable"] for c in cells])),("12",np.array([c["usable"] and c["ipt"] in (1,2,3) for c in cells])),("16",np.array([c["usable"] and c["ipt"] in (0,1,2,3) for c in cells]))]:
 print(name,"theta0"); block("J_analytic","w_analytic_MeV",None,mask)
 print(name,"fitted"); block("J_fitted","w_fitted_MeV",None,mask)
