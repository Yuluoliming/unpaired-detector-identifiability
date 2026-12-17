
import json, numpy as np, sys
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
sys.path.insert(0,str(R/"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml"))
import seed40_covariance as base
logr,dev,_,_,_,_,_=base.load_products()
for j,seed in enumerate(range(100,140)):
    h=json.loads((R/f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_seed40_{seed}/hist_validation_highpt.json").read_text())
    for row in h["rows"]:
        c=row["ieta"]*5+row["ipt"]; logr[c,j]=np.log(row["sigma_sim_MeV"]/row["sigma_data_MeV"]); dev[c,j]=row["dev"]
av=np.where(np.all(np.isfinite(logr),axis=1))[0]
a=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json").read_text())
cells=np.array([[c["ieta"],c["ipt"]] for c in a["cells"]])
idx={(int(x),int(y)):k for k,(x,y) in enumerate(cells)}
fn=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/fisher_norm_result.json").read_text())
for key in ["19|w_model","19|sigma_data","16|w_model","16|sigma_data"]:
    n=int(key.split("|")[0]); avn=av if n==19 else np.array([c for c in av if c%5!=4])
    rows=[idx[(int(c)//5,int(c)%5)] for c in avn]
    C=np.cov(logr[avn],ddof=1)
    u=np.array(fn[key]["u"]); tot=float(u@C@u)
    contrib=(u[:,None]*u[None,:])*C
    diag=np.diag(contrib)/tot
    print("=== ",key,"tot",tot)
    for k,(r,d) in enumerate(zip(rows,diag)):
        if d>0.01: print(cells[r][0],cells[r][1],round(float(d)*100,2))
    print("highpt",sum(float(d) for r,d in zip(rows,diag) if cells[r][1]==4)*100)
    print("offdiag total",100*(tot-np.trace(contrib))/tot)
