
import json, numpy as np
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json"))
cells=d["cells"]
models=d["c_models"]
names=[n for n in models if n in cells[0]["predictions"]]
print("models",names)
# collect per-cell x0..x3 via least squares over model pt components
X=[]; Y=[]; maxdiff=0
for c in cells:
    if not c["usable"]: continue
    rows=[]; rhs=[]
    for n in names:
        a0,s,b,se,sp=models[n]["params"]
        comp=c["predictions"][n]["components_GeV2"]
        rows.append([a0*a0,2*a0*a0*s,a0*a0*s*s,b*b])
        rhs.append(comp["pt"])
        # check eta/phi components
    A=np.array(rows); y=np.array(rhs)
    coef,res,rank,sv=np.linalg.lstsq(A,y,rcond=None)
    X.append(coef)
    # validate all models
    for n in names:
        a0,s,b,se,sp=models[n]["params"]
        pred=np.dot([a0*a0,2*a0*a0*s,a0*a0*s*s,b*b],coef)
        maxdiff=max(maxdiff,abs(pred-c["predictions"][n]["components_GeV2"]["pt"]))
    # eta/phi x4,x5
    n0=names[0]; se0=models[n0]["params"][3]; sp0=models[n0]["params"][4]
    x4=c["predictions"][n0]["components_GeV2"]["eta"]/se0**2
    x5=c["predictions"][n0]["components_GeV2"]["phi"]/sp0**2
    X[-1]=np.append(coef,[x4,x5])
X=np.array(X)
print("rank/sv",rank,sv)
print("max pt reconstruction diff",maxdiff)
print("x ranges")
for j in range(6): print(j, X[:,j].min(), X[:,j].max())
# predicted for theta0, fitted, rochester
for label,th in [("toy",(.009,0,.00033,.0003,.0001)),("fitted",(.00913,.406,.00034,.000325,.0001)),("roch",(.009133141905052619,.4060233953798839,.0003403949915216614,.00032520792877746834,1.3110235726156939e-05))]:
    pred=np.sqrt(np.maximum(X@np.array([th[0]**2,2*th[0]**2*th[1],th[0]**2*th[1]**2,th[2]**2,th[3]**2,th[4]**2]),0))
    print(label, pred.min(),pred.max(), pred[:5])
