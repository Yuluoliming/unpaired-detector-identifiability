
import numpy as np
p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/zqedoff_smoke/smoke.csv"
cols = ("source,weight,onia_m,onia_pt,onia_y,onia_phi,b1_m,b1_pt,b1_y,b1_phi,b2_m,b2_pt,b2_y,b2_phi,"
        "a1_m,a1_pt,a1_y,a1_phi,a2_m,a2_pt,a2_y,a2_phi,ng1,g1_e,g1_px,g1_py,g1_pz,"
        "ng2,g2_e,g2_px,g2_py,g2_pz,ngam_decaychain,ngam_other,flag_other_qed,n_extra_mu,n_onia,n_hard_cand").split(",")
a = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2, usecols=range(1, len(cols)))
num = cols[1:]
CI = {c:i for i,c in enumerate(num)}
print("rows", a.shape[0])
for mu in ("1","2"):
    d = a[:, [CI["b"+mu+"_pt"],CI["b"+mu+"_y"],CI["b"+mu+"_phi"],CI["b"+mu+"_m"]]] - a[:, [CI["a"+mu+"_pt"],CI["a"+mu+"_y"],CI["a"+mu+"_phi"],CI["a"+mu+"_m"]]]
    print("mu"+mu, "max|dpt|=%.3e max|dy|=%.3e max|dphi|=%.3e max|dm|=%.3e frac_exact=%.6f" % (
        np.abs(d[:,0]).max(), np.abs(d[:,1]).max(), np.abs(d[:,2]).max(), np.abs(d[:,3]).max(),
        np.mean(np.all(d==0,axis=1))))
print("ng sum", (a[:,CI["ng1"]]+a[:,CI["ng2"]]).sum(), "max", (a[:,CI["ng1"]]+a[:,CI["ng2"]]).max())
print("ngam_decaychain sum", a[:,CI["ngam_decaychain"]].sum())
def four(m,pt,y,phi):
    px=pt*np.cos(phi); py=pt*np.sin(phi); mt=np.sqrt(m*m+pt*pt); pz=mt*np.sinh(y); e=mt*np.cosh(y)
    return np.stack([e,px,py,pz],1)
b1=four(a[:,CI["b1_m"]],a[:,CI["b1_pt"]],a[:,CI["b1_y"]],a[:,CI["b1_phi"]])
b2=four(a[:,CI["b2_m"]],a[:,CI["b2_pt"]],a[:,CI["b2_y"]],a[:,CI["b2_phi"]])
a1=four(a[:,CI["a1_m"]],a[:,CI["a1_pt"]],a[:,CI["a1_y"]],a[:,CI["a1_phi"]])
a2=four(a[:,CI["a2_m"]],a[:,CI["a2_pt"]],a[:,CI["a2_y"]],a[:,CI["a2_phi"]])
P=b1+b2
def bst(v,P):
    beta=P[:,1:]/P[:,0:1]; b2s=np.sum(beta*beta,1); gam=1/np.sqrt(np.maximum(1-b2s,1e-300))
    bdot=np.sum(beta*v[:,1:],1); coef=(gam-1)*bdot/np.maximum(b2s,1e-300)
    out=np.empty_like(v); out[:,0]=gam*(v[:,0]-bdot); out[:,1:]=v[:,1:]+(coef-gam*v[:,0])[:,None]*beta
    return out
r1=bst(b1,P); r2=bst(b2,P); s1=bst(a1,P); s2=bst(a2,P)
x1=np.linalg.norm(s1[:,1:],axis=1)/np.maximum(np.linalg.norm(r1[:,1:],axis=1),1e-300)
x2=np.linalg.norm(s2[:,1:],axis=1)/np.maximum(np.linalg.norm(r2[:,1:],axis=1),1e-300)
print("x1 min/max/mean(1-x)", x1.min(), x1.max(), np.mean(1-x1))
print("x2 min/max/mean(1-x)", x2.min(), x2.max(), np.mean(1-x2))
print("frac x==1 both", np.mean((x1==1)&(x2==1)))
def mass_of(v):
    m2=v[:,0]**2-np.sum(v[:,1:]**2,axis=1); return np.sqrt(np.maximum(m2,0))
mp=mass_of(a1+a2); print("post mass med", np.median(mp), "in 60-120", np.count_nonzero((mp>=60)&(mp<=120)))
print("onia_m vs b1+b2 mass max diff", np.abs(mass_of(b1+b2)-a[:,CI["onia_m"]]).max())
