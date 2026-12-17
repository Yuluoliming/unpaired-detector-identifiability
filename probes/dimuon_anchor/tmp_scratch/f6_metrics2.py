
import json, numpy as np
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json")); cells=[c for c in d["cells"] if c["usable"]]
models=d["c_models"]; names=[n for n in models if n in cells[0]["predictions"]]
X=[]
for c in cells:
    rows=[]; rhs=[]
    for n in names:
        a0,s,b,se,sp=models[n]["params"]; comp=c["predictions"][n]["components_GeV2"]
        rows.append([a0*a0,2*a0*a0*s,a0*a0*s*s,b*b]); rhs.append(comp["pt"])
    coef=np.linalg.lstsq(np.array(rows),np.array(rhs),rcond=None)[0]
    n0=names[0]; se0=models[n0]["params"][3]; sp0=models[n0]["params"][4]
    X.append(np.append(coef,[c["predictions"][n0]["components_GeV2"]["eta"]/se0**2,c["predictions"][n0]["components_GeV2"]["phi"]/sp0**2]))
X=np.array(X); meas=np.array([c["sigma_meas_GeV"] for c in cells]); err=np.array([c["sigma_meas_err_GeV"] for c in cells])
def pred(th): return np.sqrt(np.maximum(X@np.array([th[0]**2,2*th[0]**2*th[1],th[0]**2*th[1]**2,th[2]**2,th[3]**2,th[4]**2]),0))
def met(p,mask):
    pp=p[mask]; mm=meas[mask]; ee=err[mask]; r=pp/mm
    return dict(n=int(mask.sum()),pearson=float(np.corrcoef(pp,mm)[0,1]),rms_log=float(np.sqrt(np.mean(np.log(r)**2))),chi2=float(np.sum(((pp-mm)/ee)**2)),chi2_per_cell=float(np.sum(((pp-mm)/ee)**2)/mask.sum()),median_ratio=float(np.median(r)),n_pass=int(np.sum(np.abs(r-1)<.1)))
train=np.array([c["ipt"] in (1,2,3) for c in cells]); lo=np.array([c["ipt"] in (0,1,2,3) for c in cells])
for label,th in [("toy",(.009,0,.00033,.0003,.0001)),("fitted",(.00913,.406,.00034,.000325,.0001)),("roch",(.009133141905052619,.4060233953798839,.0003403949915216614,.00032520792877746834,1.3110235726156939e-05))]:
 p=pred(th); print(label); print(" all",met(p,np.ones(19,bool))); print(" train12",met(p,train)); print(" pt<40",met(p,lo))
