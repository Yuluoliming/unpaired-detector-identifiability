
import json
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k56/e2e_lowstat_summary.json"
d = json.load(open(p, encoding="utf-8"))
k = d["K6"]
print("paired_boot:", json.dumps(k.get("paired_boot")))
print("bootstrap:", json.dumps(k.get("bootstrap")))
print("pooled dmu all A:", k["pooled_dmu"]["all"]["modelA"])
for ex in k["examples"]:
    if ex.get("dmu_A_err_boot") is not None or (ex.get("dmu_A_boot_n_ok") is not None):
        print(ex["label"], "status", ex["status"], "n_eff", ex["n_eff"],
              "dmuA", ex["dmu_A"], "indep", ex["dmu_A_err"], "boot", ex["dmu_A_err_boot"],
              "n_ok", ex["dmu_A_boot_n_ok"], "mom", ex["dmu_A_mom_paired"])
