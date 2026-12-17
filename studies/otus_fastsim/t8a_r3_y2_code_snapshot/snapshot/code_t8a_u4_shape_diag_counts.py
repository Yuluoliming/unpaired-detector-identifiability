import json, os
import numpy as np
PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
out = {}
for st in ("jpsi", "psi2s", "ups1s"):
    p = os.path.join(PROJECT, "work", "priors", "fsr_v2", "%s_fsr_v2.npz" % st)
    z = np.load(p)
    p1, e1 = z["a1_pt"].astype(float), z["a1_eta"].astype(float)
    p2, e2 = z["a2_pt"].astype(float), z["a2_eta"].astype(float)
    acc = (p1 > 3.5) & (np.abs(e1) < 2.4) & (p2 > 3.5) & (np.abs(e2) < 2.4)
    out[st] = {"n": int(acc.size), "n_acceptance": int(acc.sum()), "frac": float(acc.mean()),
               "n_eff_weighted": float(z["weight"].sum() ** 2 / (z["weight"] ** 2).sum()) if "weight" in z else None,
               "onia_pt_median_GeV": float(np.median(z["onia_pt"]))}
print(json.dumps(out, indent=2))
