# -*- coding: utf-8 -*-
"""Per-cell view of the three sigma_delta variants: the delta_c, how much of the prior they use, and the chi2
the delta rows contribute.  Reads kdelta.json; writes kdelta_view.json."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

os.environ["KF_J_MODEL"] = "ktheta_v5_J_jpg2full_full.json"
import kfit as KF

KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]

D = json.load(open(os.path.join(HERE, "kdelta.json"), encoding="utf-8"))
out = {"names": D["names"], "variants": {}}
for name, v in D["variants"].items():
    sd = v["sigma_delta"]
    x = np.array(v["par"], float)
    per_res = {}
    rows_chi2 = 0.0
    for res in ("Z", "J"):
        cells = KF.CELLS[res]
        i = 12 if res == "Z" else 32
        per = {}
        for c in cells:
            per[c] = x[i:i + 4]
            i += 4
        Lr = sum(float(per[c][0]) for c in cells)
        base, der, S = KF.model(res)
        fw, mean, var, chg, M = KF.model_moments(x[:12], res, base, der, S)
        per_res[res] = {}
        for c in cells:
            delta = float(per[c][0] / (Lr * M[c]) - 1.0)
            ratio = delta / sd[res]
            rows_chi2 += ratio ** 2
            per_res[res][str(c)] = {"M": float(M[c]), "N_m": float(per[c][0]), "delta": delta, "ratio": ratio}
    flat = np.array([abs(per_res[res][str(c)]["ratio"]) for res in ("Z", "J") for c in KF.CELLS[res]])
    out["variants"][name] = {"sigma_delta": sd, "chi2": v["chi2"], "delta_row_chi2": float(rows_chi2),
                             "max_abs_ratio": float(flat.max()), "median_abs_ratio": float(np.median(flat)),
                             "n_cells": int(flat.size), "cells": per_res,
                             "max_shift_over_sigma": v.get("max_shift_over_sigma")}
    print("%-7s chi2 %8.2f  delta rows chi2 %6.2f  max |delta/sd| %.3f  median %.3f  max shift %.3f sigma"
          % (name, v["chi2"], rows_chi2, flat.max(), np.median(flat), v.get("max_shift_over_sigma", 0.0)), flush=True)
json.dump(out, open(os.path.join(HERE, "kdelta_view.json"), "w", encoding="utf-8"), indent=1)
print("wrote kdelta_view.json", flush=True)
