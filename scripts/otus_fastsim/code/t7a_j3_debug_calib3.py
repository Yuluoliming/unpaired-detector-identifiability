# -*- coding: utf-8 -*-
import json, sys
sys.path.insert(0, "tests/unit")
import numpy as np
from test_metrics_v2 import synthetic_dataset, _evaluate

def stats(vals):
    a = np.asarray([v for v in vals if v is not None], float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "undefined": len(vals)-int(a.size),
            "mean": float(a.mean()), "std": float(a.std(ddof=1)),
            "q05": float(np.percentile(a,5)), "q95": float(np.percentile(a,95)),
            "min": float(a.min()), "max": float(a.max()),
            "n_gt3": int(np.sum(np.abs(a)>3))}

# --- core calibration n=400: inspect undefined cells
d = synthetic_dataset(seed=20261106, n_per_cell=400)
r = _evaluate(d, components=("C1","C3","C4"), n_boot=40, mmd_max_points=400)
out = {}
for comp, key in (("C1_f3","f3"),("C1_f5","f5"),("C3_off","offset"),("C3_wid","width_ratio")):
    sec = "C1" if comp.startswith("C1") else "C3"
    out[comp] = stats([c[key]["z"] for c in r[sec]["cells"]])
out["C4"] = stats([c["z"] for c in r["C4"]["cells"]])
for c in r["C1"]["cells"]:
    if c["f3"]["z"] is None:
        out.setdefault("C1_f3_none_cells", []).append({"label": c["label"],
            "cell": c["cell"], "f3_block": c["f3"]})
print("CORE400 " + json.dumps(out))

# --- f5 calibration with heavy-tailed truth, n=4000
tail = {"tail_frac": 0.02, "tail_scale": 6.0}
d2 = synthetic_dataset(seed=20261111, n_per_cell=4000, truth_kwargs=tail, model_kwargs=tail)
r2 = _evaluate(d2, components=("C1","C3"), n_boot=50)
out2 = {"C1_f3": stats([c["f3"]["z"] for c in r2["C1"]["cells"]]),
        "C1_f5": stats([c["f5"]["z"] for c in r2["C1"]["cells"]]),
        "C3_off": stats([c["offset"]["z"] for c in r2["C3"]["cells"]]),
        "C3_wid": stats([c["width_ratio"]["z"] for c in r2["C3"]["cells"]]),
        "exceed_f3": r2["C1"]["summary"]["n_cells_exceed_f3"],
        "exceed_f5": r2["C1"]["summary"]["n_cells_exceed_f5"],
        "exceed_c3": r2["C3"]["summary"]["n_cells_exceed"],
        "f5_truth_first5": [c["f5"]["truth"] for c in r2["C1"]["cells"][:5]],
        "f3_truth_first5": [c["f3"]["truth"] for c in r2["C1"]["cells"][:5]]}
print("F5TAIL4000 " + json.dumps(out2))
