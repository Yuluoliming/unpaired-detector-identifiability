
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
X=np.array(X)
th=(.00913,.406,.00034,.000325,.0001)
p=np.sqrt(np.maximum(X@np.array([th[0]**2,2*th[0]**2*th[1],th[0]**2*th[1]**2,th[2]**2,th[3]**2,th[4]**2]),0))
a=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json")); ca=[c for c in a["cells"] if c["usable"]]
wf=np.array([c["w_fitted_MeV"] for c in ca])/1000
print("pair vs analytic fitted widths ratio", np.min(p/wf),np.max(p/wf),np.median(p/wf))
print("max rel",np.max(np.abs(p/wf-1)))
