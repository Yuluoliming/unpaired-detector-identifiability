import json, os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
p = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a", "U1_k5_recheck.json")
d = json.load(open(p, encoding="utf-8"))
k5 = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T4c", "K5_crosscheck.json"), encoding="utf-8"))
pool = []
for side, sd in k5["peaks"]["ups1s"]["sides"].items():
    for c in sd.get("cells", []):
        sw = c.get("sum_w_biased")
        ne = c.get("n_eff_biased")
        if sw is not None and ne is not None and ne >= 200.0 and sw < 500.0:
            pool.append({"cell": "%s/%s" % ("ups1s", side) + "/" + c["label"], "sum_w_biased": sw, "n_eff_biased": ne})
d["bootstrap_overlay"]["pending_cell_pool"] = {
    "description": "Upsilon(1S) cells that were eligible for bootstrap (n_eff_biased>=200) and use the low-stat fit path (sum_w_biased<500); the 3 pending cells are a subset of this pool, exact identity not serialised because the run was aborted. Values read from verify/T4c/K5_crosscheck.json peaks.ups1s.sides.<side>.cells[].",
    "candidate_cells": pool,
    "n_candidates": len(pool),
}
tmp = p + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(d, f, indent=1, ensure_ascii=False)
os.replace(tmp, p)
print("patched", os.path.getsize(p), "candidates", len(pool))
for c in pool: print(c["cell"], c["sum_w_biased"], c["n_eff_biased"])
