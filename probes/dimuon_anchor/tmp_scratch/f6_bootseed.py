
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
X=np.array(X); meas=np.array([c["sigma_meas_GeV"] for c in cells])
def pred(th): return np.sqrt(np.maximum(X@np.array([th[0]**2,2*th[0]**2*th[1],th[0]**2*th[1]**2,th[2]**2,th[3]**2,th[4]**2]),0))
for label,th in [("toy",(.009,0,.00033,.0003,.0001)),("fitted",(.00913,.406,.00034,.000325,.0001)),("3p",(.010504205110109436,.38990282471276005,9.77961868494486e-05,.0003,.0001))]:
 p=pred(th); print(label)
 for seed in [1,2,3,20261105,20261106]:
  rng=np.random.default_rng(seed); vals=[]
  for _ in range(2000):
   idx=rng.integers(0,19,19)
   if np.std(p[idx])==0 or np.std(meas[idx])==0: continue
   vals.append(np.corrcoef(p[idx],meas[idx])[0,1])
  print(seed, np.percentile(vals,[2.5,50,97.5]))
