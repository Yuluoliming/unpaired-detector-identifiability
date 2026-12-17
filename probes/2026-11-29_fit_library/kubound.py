"""Turn the U-boundary probe number into a systematic-table row.

Source: probes/2026-11-28_z_weights/z_weights_v3.json, key cross_checks.boundary_25_minus_30.
That vector is the change in the twelve parameters when the U table's free region is cut at 25 GeV
instead of 30 GeV, projected through the probe's own model sensitivity (z_weights_v3.py line 218:
b25 = -(proj @ (st["ATLAS, 25"] - st["ATLAS, 30"])) / err) and expressed in units of the joint
fit's statistical error.  It is not a refit: the twelve are not re-minimised, the model change is
projected with the probe's fixed sensitivity matrix.  That limitation is what the caveat says.

Writes kubound.json next to this file.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "probes", "2026-11-28_z_weights", "z_weights_v3.json")
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
         "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]

with open(SRC, encoding="utf-8") as f:
    d = json.load(f)
vec = d["cross_checks"]["boundary_25_minus_30"]
out = {"names": NAMES, "unit": "joint-fit statistical error",
       "source": "probes/2026-11-28_z_weights/z_weights_v3.json",
       "key": "cross_checks.boundary_25_minus_30",
       "boundary_main_GeV": d.get("boundary"), "boundary_cross_GeV": d.get("cross_check"),
       "vector": [float(vec[n]) for n in NAMES]}
out["abs_max"] = max(abs(v) for v in out["vector"])
with open(os.path.join(HERE, "kubound.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("max |move| %.4f (%s)" % (out["abs_max"], NAMES[out["vector"].index(max(out["vector"], key=abs))]))
print(" ".join("%s %+.3f" % (n, v) for n, v in zip(NAMES, out["vector"])))
