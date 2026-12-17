
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
sys.path.insert(0,str(ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml"))
import seed40_covariance as base
logr,dev,_,_,_,_,_=base.load_products()
for j,seed in enumerate(range(100,140)):
    h=json.loads((ROOT/f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_seed40_{seed}/hist_validation_highpt.json").read_text())
    for row in h["rows"]:
        c=row["ieta"]*5+row["ipt"]; logr[c,j]=np.log(row["sigma_sim_MeV"]/row["sigma_data_MeV"]); dev[c,j]=row["dev"]
av=np.where(np.all(np.isfinite(logr),axis=1))[0]
a=json.loads((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json").read_text())
J=np.array([c["J_analytic"] for c in a["cells"]]); w=np.array([c["w_analytic_MeV"] for c in a["cells"]])/1000
sm=np.array([c["sigma_meas_MeV"] for c in a["cells"]])/1000
err=np.array([c["err_meas_pct"] for c in a["cells"]])/100
cells=np.array([[c["ieta"],c["ipt"]] for c in a["cells"]])
idx={(int(x),int(y)):k for k,(x,y) in enumerate(cells)}
theta=np.array([0.0090,3.3e-4,3.0e-4,1.0e-4])

def calc(rows,C,denom):
    A=(J@np.diag(theta))[rows]/denom[rows,None]
    F=A.T@np.diag(1/err[rows]**2)@A
    ev,V=np.linalg.eigh(F)
    u=A@V[:,0]; u=u/np.linalg.norm(u)
    stat=float(np.sqrt(u@np.diag(err[rows]**2)@u))
    seed=float(np.sqrt(u@C@u))
    marg=np.sqrt(np.diag(np.linalg.inv(F)))
    return dict(stat=stat,seed=seed,ratio=seed/stat,cond=float(ev[-1]/ev[0]),marg=marg.tolist(),
                v=V[:,0].tolist(),u=u.tolist(),ev=ev.tolist())
av16=np.array([c for c in av if c%5!=4]); av19=av
rows19=[idx[(int(c)//5,int(c)%5)] for c in av19]; rows16=[idx[(int(c)//5,int(c)%5)] for c in av16]
C19=np.cov(logr[av19],ddof=1); C16=np.cov(logr[av16],ddof=1)
out={}
for name,rows,C in (("19",rows19,C19),("16",rows16,C16)):
    for dname,denom in (("w_model",w),("sigma_data",sm)):
        o=calc(rows,C,denom)
        print(name,dname,"stat %.4f%% seed %.3f%% ratio %.2f cond %.1f"%(100*o["stat"],100*o["seed"],o["ratio"],o["cond"]))
        print("  marg%%",[round(100*x,3) for x in o["marg"]],"v",[round(x,4) for x in o["v"]])
        out[name+"|"+dname]=o
        if name=="19":
            u=np.array(o["u"]); contrib=np.outer(u,u)*C; tot=float(u@C@u)
            print("  diag share pct",[round(100*contrib[i,i]/tot,1) for i in range(len(u))])
            print("  eig",[float(x) for x in np.linalg.eigvalsh(C)])
json.dump(out,open(ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/fisher_norm_result.json","w"),indent=1)
