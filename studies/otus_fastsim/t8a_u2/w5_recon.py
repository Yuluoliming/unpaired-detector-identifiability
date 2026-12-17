
import json, os
import numpy as np
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")

z = np.load("D:/otus_program_data/otus_fastsim/priors/fsr_v2/z_fsr_v2.npz")
print("z_fsr_v2 keys:", len(z.files))
print(sorted(z.files)[:80])
print("n =", z["weight"].size, "weight min/max", z["weight"].min(), z["weight"].max())
print("onia_m min/med/max", z["onia_m"].min(), np.median(z["onia_m"]), z["onia_m"].max())
for k in ["b1_m","b2_m","a1_m","a2_m","b1_pt","a1_pt","ng1","ng2","n_extra_mu","n_hard_cand"]:
    v = z[k]
    print(k, v.dtype, v.shape, "min", v.min(), "max", v.max())

# x in onia rest frame from stored four-vectors
def four(prefix):
    return np.stack([z[prefix+"_e"], z[prefix+"_px"], z[prefix+"_py"], z[prefix+"_pz"]], axis=1)
b1, b2, a1, a2 = four("b1"), four("b2"), four("a1"), four("a2")
p_tot = b1 + b2
def boost_to_rest(v, ptot):
    beta = ptot[:,1:]/ptot[:,0:1]
    b2_ = np.sum(beta*beta, axis=1)
    gam = 1/np.sqrt(np.maximum(1-b2_, 1e-300))
    vp = v.copy()
    for i in range(1,4):
        vp[:,i] = v[:,i] + beta[:,i-1]*((gam-1)/np.maximum(b2_,1e-300)*np.sum(beta*v[:,1:],axis=1) - gam*v[:,0])
    vp[:,0] = gam*(v[:,0] - np.sum(beta*v[:,1:], axis=1))
    return vp
bs = boost_to_rest(b1, p_tot); bs2 = boost_to_rest(b2, p_tot)
as_ = boost_to_rest(a1, p_tot); as2 = boost_to_rest(a2, p_tot)
xb1 = np.linalg.norm(bs[:,1:],axis=1); xa1 = np.linalg.norm(as_[:,1:],axis=1)
xb2 = np.linalg.norm(bs2[:,1:],axis=1); xa2 = np.linalg.norm(as2[:,1:],axis=1)
x1 = xa1/np.maximum(xb1,1e-300); x2 = xa2/np.maximum(xb2,1e-300)
print("z <1-x>", np.mean(0.5*(2-x1-x2)), "frac identical", np.mean((np.abs(b1-a1).max(axis=1)==0)&(np.abs(b2-a2).max(axis=1)==0)))
print("x1 max", x1.max(), "x2 max", x2.max())

# 12353 gen mass from pseudo
p = np.load("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz")
print("\npseudo keys:", p.files)
print("n rows", p["reco_pt1"].size, "n_val_events", int(p["n_val_events"]) if "n_val_events" in p.files else None)
def mass_from(prefix):
    pt1=p[prefix+"_pt1"]; eta1=p[prefix+"_eta1"]; phi1=p[prefix+"_phi1"]
    pt2=p[prefix+"_pt2"]; eta2=p[prefix+"_eta2"]; phi2=p[prefix+"_phi2"]
    def mom(pt,eta,phi):
        px=pt*np.cos(phi); py=pt*np.sin(phi); pz=pt*np.sinh(eta); e=np.sqrt(px*px+py*py+pz*pz+0.1056583755**2)
        return np.stack([e,px,py,pz],1)
    s=mom(pt1,eta1,phi1)+mom(pt2,eta2,phi2)
    m2=s[:,0]**2-np.sum(s[:,1:]**2,axis=1)
    return np.sqrt(np.maximum(m2,0.0))
mg = mass_from("gen"); mr = mass_from("reco")
print("12353 gen m: n", mg.size, "min/med/max", mg.min(), np.median(mg), mg.max())
print("in 60-120:", np.count_nonzero((mg>=60)&(mg<=120)))
print("12353 reco m: median", np.median(mr), "in 60-120", np.count_nonzero((mr>=60)&(mr<=120)))

zp = np.load(r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz")
print("\nzprior keys:", zp.files[:20], "z__m", zp["z__m"].size, zp["z__m"].min(), np.median(zp["z__m"]), zp["z__m"].max())
