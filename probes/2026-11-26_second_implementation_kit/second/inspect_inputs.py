# -*- coding: utf-8 -*-
import os, sys
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "4"
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "inputs")
t = np.load(os.path.join(D, "task.npz"), allow_pickle=False)
for k in t.files:
    print(k, t[k].dtype, t[k].shape, t[k])
for name in ["data_Z", "data_J", "ref1_Z", "ref1_J", "ref2_Z", "ref2_J", "model_Z", "model_J", "vm_00_Z", "vm_00_J", "vm_23_Z", "vm_23_J"]:
    f = np.load(os.path.join(D, name + ".npz"), allow_pickle=False)
    print("==", name)
    n = int(f["n_pair_draws"])
    for k in f.files:
        a = f[k]
        if a.ndim == 0:
            print("  ", k, a.dtype, a)
        else:
            print("  ", k, a.dtype, a.shape, "min", a.min(), "max", a.max(), "nonfinite", int((~np.isfinite(a)).sum()))
    q = f["q"]
    print("   opposite charges:", bool(np.all(q[:n] == -q[n:])), " q values", np.unique(q), " first muon positive frac", float(np.mean(q[:n] > 0)))
    w = f["weight"]
    print("   weight unique count", np.unique(w).size, "sum", w.sum())
    print("   r<=-1.5:", int((f["r"] <= -1.5).sum()), " |eta_gen|>=2.4:", int((np.abs(f["eta_gen"]) >= 2.4).sum()), " |eta_reco|>=2.4:", int((np.abs(f["eta_reco"]) >= 2.4).sum()))
