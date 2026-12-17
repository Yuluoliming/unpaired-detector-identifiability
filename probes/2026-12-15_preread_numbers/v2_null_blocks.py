# -*- coding: utf-8 -*-
"""The null distribution of the six chi2 blocks and of X, from the 200 replicas of the empty world (V2) of FGV1, recomputed
from the part files (not from the verdict file), next to the same blocks of the data solution.  CPU, reads only.

Known answers, written before the first run:
  KN1  200 replicas, numbered 0 to 199, each once; every solve stopped on its stop line or the count of those that did not is printed
  KN2  mean, s.d. and the line 3 w above the mean of X equal the numbers stored in the FGV1 verdict (205.47, 19.79, 266.2870)
       to 1e-9 relative
usage: python -B v2_null_blocks.py
"""
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.stdout.reconfigure(encoding="utf-8")
NAMES = ["Z phi rows", "Z group means", "Z group variances", "J/psi phi rows", "J/psi group means", "J/psi group variances"]


def main():
    copies = []
    for p in sorted(glob.glob(os.path.join(ROOT, "studies", "FGV1", "parts", "v2_b*.json"))):
        j = json.load(open(p, encoding="utf-8"))
        assert j["world"] == "V2"
        copies += j["copies"]
    kk = sorted(c["kk"] for c in copies)
    ka1 = kk == list(range(200))
    nostop = sum(not c["solver"]["stopped_on_stop_line"] for c in copies)
    B = np.array([[v for part in c["chi2"][:2] for v in part] for c in copies])
    X = np.array([c["X_charge"] for c in copies])
    sol = json.load(open(os.path.join(ROOT, "studies", "FGDATA1", "S2_solve.json"), encoding="utf-8"))["solves"]
    data = {k: [v for part in sol[f]["pass2"]["chi2"][:2] for v in part] for k, f in (("adopted", "fallback_mass_only_present"), ("with charge rows", "main_with_charge_C"))}
    rows = {k: sol[f]["rows_z_j"] for k, f in (("adopted", "fallback_mass_only_present"), ("with charge rows", "main_with_charge_C"))}
    out = {"replicas": len(copies), "KN1": {"numbers_0_to_199_once_each": ka1, "replicas_not_stopped_on_the_line": nostop}, "rows_and_groups_of_the_data_solution": rows, "blocks": {}}
    print("replicas", len(copies), "numbers ok", ka1, "not stopped", nostop)
    for i, n in enumerate(NAMES):
        v = B[:, i]
        m, s = float(v.mean()), float(v.std(ddof=1))
        d = data["adopted"][i]
        out["blocks"][n] = {"null_mean": m, "null_sd": s, "null_min": float(v.min()), "null_max": float(v.max()), "data_adopted": d, "data_with_charge_rows": data["with charge rows"][i],
                            "data_minus_mean_over_sd": (d - m) / s, "replicas_at_or_above_the_data": int((v >= d).sum()), "replicas_at_or_below_the_data": int((v <= d).sum())}
        print("%-24s null %8.1f +- %5.1f  (%.1f to %.1f)   data %8.1f  (with charge rows %8.1f)   z %+5.1f   above %3d below %3d" % (n, m, s, v.min(), v.max(), d, data["with charge rows"][i], (d - m) / s, (v >= d).sum(), (v <= d).sum()))
    mu, sd = float(X.mean()), float(X.std(ddof=1))
    w = max(sd, math.sqrt(2 * mu))
    xd = 397.20811408115964
    out["X"] = {"null_mean": mu, "null_sd": sd, "sqrt_2_mean": math.sqrt(2 * mu), "w": w, "line": mu + 3 * w, "null_min": float(X.min()), "null_max": float(X.max()), "X_data": xd,
                "excess_in_null_sd": (xd - mu) / sd, "excess_in_w": (xd - mu) / w}
    print(json.dumps(out["X"], indent=1))
    tot = B.sum(1)
    out["sum_of_the_six_blocks"] = {"null_mean": float(tot.mean()), "null_sd": float(tot.std(ddof=1)), "data": float(sum(data["adopted"])), "z": float((sum(data["adopted"]) - tot.mean()) / tot.std(ddof=1))}
    print(json.dumps(out["sum_of_the_six_blocks"]))
    json.dump(out, open(os.path.join(HERE, "v2_null_blocks.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
