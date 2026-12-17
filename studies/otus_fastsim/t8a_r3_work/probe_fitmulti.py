import sys,os,numpy as np
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0,os.path.join('repo','src'))
from otus_fastsim.anchors import fit as af
rng=np.random.default_rng(7)
cent=af.bin_centers(2.60,3.55,0.0005)
cb=af.CrystalBall(1.4812,29.85,3.0969)
model=3000*cb(cent,3.0969,0.030)+5.0
y=rng.poisson(np.clip(model,1e-9,None)).astype(float)
w2=y.copy()
for name,call in (("multi",lambda: af.multi_start(af.fit_weighted_sim,y,w2,'jpsi',alpha=1.4812,n=29.85,background='quadratic',sigma0s=(0.02,0.03,0.04,0.05))),
                  ("single",lambda: af.fit_weighted_sim(y,w2,'jpsi',alpha=1.4812,n=29.85,background='quadratic',sigma0=0.03))):
    try:
        r=call(); print(name,"OK",r.names,list(np.round(r.params,6)),r.chi2_ndf,r.extra)
    except Exception:
        import traceback; traceback.print_exc()
