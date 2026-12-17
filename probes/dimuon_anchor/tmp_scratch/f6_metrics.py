
import json, numpy as np
from scipy import stats
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json"))
cells=[c for c in d["cells"] if c["usable"]]
models=d["c_models"]; names=[n for n in models if n in cells[0]["predictions"]]
X=[]
for c in cells:
    rows=[]; rhs=[]
    for n in names:
        a0,s,b,se,sp=models[n]["params"]
        comp=c["predictions"][n]["components_GeV2"]
        rows.append([a0*a0,2*a0*a0*s,a0*a0*s*s,b*b]); rhs.append(comp["pt"])
    coef=np.linalg.lstsq(np.array(rows),np.array(rhs),rcond=None)[0]
    n0=names[0]; se0=models[n0]["params"][3]; sp0=models[n0]["params"][4]
    x4=c["predictions"][n0]["components_GeV2"]["eta"]/se0**2
    x5=c["predictions"][n0]["components_GeV2"]["phi"]/sp0**2
    X.append(np.append(coef,[x4,x5]))
X=np.array(X)
meas=np.array([c["sigma_meas_GeV"] for c in cells]); err=np.array([c["sigma_meas_err_GeV"] for c in cells])
print("n",len(cells),"meas",meas.min(),meas.max())
def pred(th):
    return np.sqrt(np.maximum(X@np.array([th[0]**2,2*th[0]**2*th[1],th[0]**2*th[1]**2,th[2]**2,th[3]**2,th[4]**2]),0))
def met(p):
    r=p/meas; return dict(pearson=float(np.corrcoef(p,meas)[0,1]), rms=float(np.sqrt(np.mean(np.log(r)**2))), chi2=float(np.sum(((p-meas)/err)**2)), chi2_19=float(np.sum(((p-meas)/err)**2)/19), med=float(np.median(r)), npass=int(np.sum(np.abs(r-1)<.1)))
for label,th in [("toy",(.009,0,.00033,.0003,.0001)),("fitted",(.00913,.406,.00034,.000325,.0001)),("roch",(.009133141905052619,.4060233953798839,.0003403949915216614,.00032520792877746834,1.3110235726156939e-05)),("fit3p",(.010504205110109436,.38990282471276005,9.77961868494486e-05,.0003,.0001)),("fit5p",(.009492784463464502,.45172356849633133,3.3049043248606845e-31,.0008614993354855603,1.000000000000002e-06))]:
    p=pred(th); print(label,met(p))
# check 3p stored prediction agrees
p3=pred((.010504205110109436,.38990282471276005,9.77961868494486e-05,.0003,.0001))
p3s=np.array([c["predictions"]["fit_all_3p"]["sigma_m_GeV"] for c in cells])
print("3p max diff",np.max(np.abs(p3-p3s)))
# bootstrap
def boot(p,seed=20261105,B=2000):
    rng=np.random.default_rng(seed); n=len(p); vals=[]
    for _ in range(B):
        idx=rng.integers(0,n,n)
        if np.std(p[idx])==0 or np.std(meas[idx])==0: continue
        vals.append(np.corrcoef(p[idx],meas[idx])[0,1])
    return np.array(vals)
for label,th in [("toy",(.009,0,.00033,.0003,.0001)),("fitted",(.00913,.406,.00034,.000325,.0001)),("fit3p",(.010504205110109436,.38990282471276005,9.77961868494486e-05,.0003,.0001))]:
    p=pred(th); b=boot(p); print(label,"pearson",np.corrcoef(p,meas)[0,1],"CI",np.percentile(b,[2.5,50,97.5]),"n",len(b))
# training subset
train=np.array([(c["ieta"] in range(4)) and (c["ipt"] in (1,2,3)) for c in cells])
print("train count",train.sum())
for label,th in [("toy",(.009,0,.00033,.0003,.0001)),("fitted",(.00913,.406,.00034,.000325,.0001))]:
    p=pred(th); print(label,"train",met(p[train]),"nontrain",met(p[~train]))
