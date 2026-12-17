"""HDREV1: inventory of the written products (names, shapes, dtypes, sums)."""
import os
for _k, _v in (("PYTHONIOENCODING", "utf-8"),):
    os.environ[_k] = _v
import json

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))

npz_order = ["A_z_B.npz", "A_z_C.npz", "A_charm_os_B.npz", "A_charm_os_C.npz",
             "A_charm_ss_B.npz", "A_charm_ss_C.npz", "A_ups_os_B.npz",
             "A_ups_os_C.npz", "A_ups_ss_B.npz", "A_ups_ss_C.npz",
             "C_charm.npz", "D_ups_z.npz"]

inv = {}
for name in npz_order:
    p = os.path.join(OUT, name)
    z = np.load(p)
    d = {}
    for k in sorted(z.files):
        a = z[k]
        item = {"shape": list(a.shape), "dtype": str(a.dtype)}
        if a.dtype == np.bool_:
            item["sum_true"] = int(a.sum())
        else:
            item["sum"] = float(a.sum())
        d[k] = item
    inv[name] = {"bytes": os.path.getsize(p), "arrays": d}

for name in ("A_counts.json", "H_counts.json"):
    inv[name] = {"bytes": os.path.getsize(os.path.join(OUT, name))}

total = sum(v["bytes"] for v in inv.values() if isinstance(v, dict) and "bytes" in v)
inv["_total_bytes"] = total
inv["_total_gb"] = round(total / 1e9, 3)

with open(os.path.join(OUT, "X_inventory.json"), "w", encoding="utf-8") as f:
    json.dump(inv, f, indent=1)

for name in npz_order:
    print(name, inv[name]["bytes"])
    for k, v in inv[name]["arrays"].items():
        print("   ", k, v["shape"], v["dtype"], v.get("sum", v.get("sum_true")))
print("total bytes", total, round(total / 1e9, 3), "GB")
