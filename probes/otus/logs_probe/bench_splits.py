import h5py, numpy as np
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/paired/delphes_pilot_pairs.h5"
with h5py.File(p, "r") as f:
    for s in ("jpsi","upsilon1s","z"):
        g=f[s]
        st=g["match_status"][:]; sp=g["split"][:]
        print(s, "n", len(sp), "splits", {int(v):int((sp==v).sum()) for v in np.unique(sp)},
              "status", {int(v):int((st==v).sum()) for v in np.unique(st)},
              "both", {int(v):int(((sp==v)&(st==0)).sum()) for v in np.unique(sp)})
    for s in ("replay_jpsi","replay_upsilon1s","replay_z"):
        g=f[s]; st=g["match_status"][:]; sp=g["split"][:]
        print(s, "reco", g["reco"].shape, "splits", {int(v):int((sp==v).sum()) for v in np.unique(sp)},
              "status0 frac", float((st==0).mean()))
    print("replay_jpsi truth sample mass mean:", end=" ")
    t=f["replay_jpsi/truth"][:]
    E=t[...,3].sum(axis=1); P=t[...,0:3].sum(axis=1); m=np.sqrt(np.maximum(E*E-(P*P).sum(axis=1),0))
    print(m.mean(), m.std())
