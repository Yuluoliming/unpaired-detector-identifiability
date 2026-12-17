# -*- coding: utf-8 -*-
"""Collect the counts and timings for the report."""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\GDRV2"
with open(os.path.join(OUT, "centres.json"), encoding="utf-8") as fh:
    CENT = json.load(fh)
tot = {"runs": 0, "pe": 0, "non_converged": 0, "recomputed": 0, "time_s": 0.0, "max_fits": 0,
       "mean_fits": [], "chi2": [], "classes": {}}
for name, rec in CENT["runs"].items():
    if not rec["active"]:
        continue
    path = os.path.join(OUT, "pe", name + ".npz")
    if not os.path.exists(path):
        continue
    with np.load(path) as z:
        cls = ("K_zero" if name == "K_zero" else "S_zero" if name == "S_zero"
               else "criterion_1" if name.startswith("K_") else "small_sample" if name.startswith("S_")
               else "far_from_zero" if name.startswith("FAR") else "criterion_2" if name.startswith("Z_")
               else "criterion_3")
        c = tot["classes"].setdefault(cls, {"runs": 0, "pe": 0, "non_converged": 0, "recomputed": 0, "time_s": 0.0,
                                            "max_fits": 0})
        n = int(z["b"].size)
        nc = int(np.count_nonzero(~z["converged"]))
        rc = int(np.count_nonzero(z["recomputed"]))
        t = float(np.sum(z["time"])) if "time" in z.files else 0.0
        mf = int(np.max(z["n_fits"]))
        for k, v in (("runs", 1), ("pe", n), ("non_converged", nc), ("recomputed", rc), ("time_s", t)):
            tot[k] += v
            c[k] += v
        c["max_fits"] = max(c["max_fits"], mf)
        tot["max_fits"] = max(tot["max_fits"], mf)
        tot["mean_fits"].append(float(np.mean(z["n_fits"])))
        tot["chi2"].append(float(np.mean(z["chi2"])))
tot["mean_fits"] = float(np.mean(tot["mean_fits"]))
tot["mean_chi2"] = float(np.mean(tot["chi2"]))
print(json.dumps(tot, indent=1))
with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
    json.dump(tot, fh, indent=1)
