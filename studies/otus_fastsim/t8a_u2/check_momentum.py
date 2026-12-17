
import numpy as np, os
d = dict(np.load("D:/otus_program_data/otus_fastsim/priors/fsr_v2/jpsi_fsr_v2.npz", allow_pickle=False))
def vec(k): return np.stack([d[k+"_e"], d[k+"_px"], d[k+"_py"], d[k+"_pz"]], 1)
b1,b2,a1,a2,g1,g2 = vec("b1"),vec("b2"),vec("a1"),vec("a2"),vec("g1"),vec("g2")
onia = np.stack([d["onia_e"], d["onia_pt"]*np.cos(d["onia_phi"]), d["onia_pt"]*np.sin(d["onia_phi"]), np.sqrt(d["onia_m"]**2+d["onia_pt"]**2)*np.sinh(d["onia_y"])],1)
r1 = b1+b2-onia
print("b1+b2-onia rel: max", np.max(np.abs(r1[:,0])/np.maximum(onia[:,0],1e-9)))
r2 = a1+a2+g1+g2-(b1+b2)
rel = np.abs(r2[:,0])/np.maximum((b1+b2)[:,0],1e-9)
print("post+photons-pre energy rel: median", np.median(rel), "p99", np.percentile(rel,99), "max", rel.max(), "frac>1e-6", np.mean(rel>1e-6))
# how many events where ng1+ng2 != number of decay-chain photons assigned?
print("frac events ng1+ng2 == ngam_decaychain?", np.mean((d["ng1"]+d["ng2"])==d["ngam_decaychain"]))
print("ngam_decaychain dist", np.bincount(d["ngam_decaychain"]))
print("events with ngam_decaychain>0 but ng1+ng2==0:", int(np.sum((d["ngam_decaychain"]>0)&(d["ng1"]+d["ng2"]==0))))
# check energies
print("mean onia E", onia[:,0].mean())
print("frac events with any muon radiation (ng1+ng2>0)", np.mean(d["ng1"]+d["ng2"]>0))
