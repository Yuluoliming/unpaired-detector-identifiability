import numpy as np
p = np.load("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/conia_pseudo_ups1s.npz")
print(p.files[:24])
for k in ("reco_pt1","reco_eta1","reco_phi1","reco_q1","reco_pt2","weight"):
    if k in p.files:
        a=p[k]; print(k, a.shape, a.dtype, float(np.min(a)), float(np.max(a)))
rng = np.random.default_rng(1)
n = p["reco_pt1"].size
i = rng.integers(0,n,2000000); j = rng.integers(0,n,2000000)
keep = i != j
i,j = i[keep], j[keep]
def four(pt,eta,phi):
    px=pt*np.cos(phi); py=pt*np.sin(phi); pz=pt*np.sinh(eta); e=np.sqrt(px*px+py*py+pz*pz+0.1056583755**2)
    return e,px,py,pz
e1,px1,py1,pz1 = four(p["reco_pt1"][i],p["reco_eta1"][i],p["reco_phi1"][i])
e2,px2,py2,pz2 = four(p["reco_pt2"][j],p["reco_eta2"][j],p["reco_phi2"][j])
m2 = (e1+e2)**2-(px1+px2)**2-(py1+py2)**2-(pz1+pz2)**2
m = np.sqrt(np.clip(m2,0,None))
sel = (m>8.5)&(m<11.0)
print("frac_in_8p5_11", float(sel.mean()), int(sel.sum()))
