import sys, json, time; sys.dont_write_bytecode=True
from common import *
t0=time.time()
d=np.load(KIT+r"\j5\data_rows.npz"); ss=np.load(KIT+r"\j5\same_sign_window.npz")
bj=json.load(open(KIT+r"\j5\background_per_cell.json"))
print({k:(d[k].dtype,d[k].shape) for k in d.files}); print({k:(ss[k].dtype,ss[k].shape) for k in ss.files}); print(bj)
D={k:d[k] for k in d.files}
for k in ("mu_lo","mu_hi","pt","absy","dphi","abs_eta_hi","mass"): D[k]=D[k].astype(np.float64)
cells=np.array(bj["cells"],dtype=int); B=np.array([float(s) for s in (bj["B"] if isinstance(bj["B"],list) else bj["B"].replace(","," ").split())])
assert len(B)==8==len(cells)
cell=D["cell"].astype(int); reg=D["region"].astype(int)
assert np.isin(cell,cells).all()
above=(D["mu_lo"]>=8)&(D["mu_hi"]>=13)
a_low=np.zeros(8); a_high=np.zeros(8); nl=np.zeros(8,int); nh=np.zeros(8,int)
for i,c in enumerate(cells):
    nl[i]=((cell==c)&above&(reg==-1)).sum(); nh[i]=((cell==c)&above&(reg==1)).sum()
    a_low[i]=0.5*B[i]/nl[i]; a_high[i]=0.5*B[i]/nh[i]
print("cells",cells,"B",B,"n_low",nl,"n_high",nh); print("a_low",a_low,"a_high",a_high)
v=np.zeros(len(cell)); ci=np.searchsorted(cells,cell) if (np.diff(cells)>0).all() else None
cidx=np.array([int(np.where(cells==c)[0][0]) for c in range(0)]) if False else None
lut={int(c):i for i,c in enumerate(cells)}
ix=np.array([lut[int(c)] for c in np.unique(cell)]); ucell=np.unique(cell)
ci=np.zeros(len(cell),int)
for c in ucell: ci[cell==c]=lut[int(c)]
v[reg==0]=1.0
m=reg==-1; v[m]=-a_low[ci[m]]
m=reg==1; v[m]=-a_high[ci[m]]
dphi_s=D["dphi"].copy()
tm={}
for c in cells:
    for r in (-1,1):
        sel=np.where((cell==c)&(reg==r))[0]
        p=ss["mass"][ss["cell"]==c].astype(np.float64)
        t=target_masses(D["mass"][sel],p)
        dphi_s[sel]=D["dphi"][sel]*t/D["mass"][sel]
        tm[(int(c),r)]=(len(sel),len(p),float(D["mass"][sel].mean()),float(t.mean()),float((D["dphi"][sel]).mean()),float(dphi_s[sel].mean()))
for k,x in tm.items(): print(k,"n,Nss,mean_mass,mean_target,mean_dphi_before,after =",x)
print("data_sum above steps:", v[above].sum(), " n pairs",len(v)," n window",(reg==0).sum()," low",(reg==-1).sum()," high",(reg==1).sum())
print("finite:", np.isfinite(v).all(), np.isfinite(dphi_s).all())
np.savez(OUT+r"\s1_data.npz", v=v, dphi_s=dphi_s, a_low=a_low, a_high=a_high, cells=cells, B=B, nl=nl, nh=nh)
print("time",time.time()-t0)
