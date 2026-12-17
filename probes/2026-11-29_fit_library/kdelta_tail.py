# -*- coding: utf-8 -*-
"""Per-cell tail ratio N_c/N_m and delta_c at each sigma_delta variant; reads kdelta.json."""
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
out = {}
for name, v in D["variants"].items():
    x = np.array(v["par"], float)
    per_res = {}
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
        per_res[res] = {str(c): {"N_m": float(per[c][0]), "N_c": float(per[c][1]),
                                 "t": float(per[c][1] / per[c][0]),
                                 "delta": float(per[c][0] / (Lr * M[c]) - 1.0)} for c in cells}
    out[name] = per_res
for name in D["variants"]:
    ts = [out[name][r][c]["t"] for r in ("Z", "J") for c in out[name][r]]
    ds = [out[name][r][c]["delta"] for r in ("Z", "J") for c in out[name][r]]
    print("%-7s t = N_c/N_m  min %.3f max %.3f   delta min %+.3f max %+.3f" % (name, min(ts), max(ts), min(ds), max(ds)),
          flush=True)
for r in ("Z", "J"):
    print(r, " ".join("%s:t=%.2f,d=%+.2f" % (c, out["design"][r][c]["t"], out["design"][r][c]["delta"])
                      for c in out["design"][r]), flush=True)
json.dump(out, open(os.path.join(HERE, "kdelta_tail.json"), "w", encoding="utf-8"), indent=1)
print("wrote kdelta_tail.json", flush=True)
