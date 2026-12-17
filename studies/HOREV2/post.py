import json, numpy as np
a=json.load(open("horev1_results.json")); b=json.load(open("rerun.json"))
# 10
mx=0
def cmp(x,y):
    global mx
    if isinstance(x,dict):
        for k in x:
            if k=="wall_s": continue
            cmp(x[k],y[k])
    elif isinstance(x,list):
        for u,v in zip(x,y): cmp(u,v)
    elif isinstance(x,float):
        mx=max(mx,abs(x-y)/max(abs(x),1e-300))
    else: assert x==y
cmp(a,b)
za=np.load("horev1_curves.npz"); zb=np.load("rerun.npz")
mc=max(np.abs(za[k]-zb[k]).max() for k in za.files)
print("10: max rel json diff",mx,"curves max abs",mc, "keys",len(za.files))
# 7
m7=0
for p,q in [("A3","B1"),("A4","B2")]:
    for c,r in a["configurations"][p]["variants"]["N"]["cells"].items():
        r2=a["configurations"][q]["variants"]["N"]["cells"][c]
        for f in ["delta1e4","s","chi2","fixed_chi2"]:
            m7=max(m7,abs(r[f]-r2[f])/max(abs(r[f]),1e-300))
print("7:",m7)
# 9
ok=True; n=0; nd=0
for cid,cf in a["configurations"].items():
    L=len(cf["lines"])
    for v,vv in cf["variants"].items():
        nbs={"Jpsi":160,"psi2S":120,"Ups":100,"Z":120}[cf["region"]]
        for c,r in vv["cells"].items():
            n+=1
            ok&= r["fixed_ndf"]==nbs-(L+2) and r["closure_ndf"]==r["fixed_ndf"]-2
            ok&= abs(za["%s|%s|%s|mu"%(cid,v,c)].shape[0]-nbs)==0
            ok&= abs(za["%s|os|%s"%(cid,c)].sum()-r["n_data"])<1e-6
        ok&= vv["sum_fixed_ndf"]==len(cf["cells"])*(nbs-(L+2))
print("9:",ok,n)
print(sum(1 for cf in a["configurations"].values() for v in cf["variants"].values() for _ in v["cells"]))
print({k:len(v["excluded_cells"]) for k,v in a["configurations"].items()}, a["wall_s"])
