import sys, os, time
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t4c_k6_common as K
import t4c_k6_run as R
K.set_bias_suffix("_interim")
t0 = time.time()
rec = R.run_k6_state("jpsi", use_cache=True, bootstrap=3, bootstrap_seed=20261109)
print("wall", round(time.time() - t0, 1), "status", rec.get("status"))
print("cell_statuses", rec["summary"]["cell_status_counts"])
print("boot_available", rec["summary"].get("paired_boot_available"))
for c in rec["cells"]:
    for name in ("dmu_over_mu", "dsigma_over_sigma"):
        for m in ("modelA", "modelB"):
            pb = c[name][m].get("paired_boot")
            if pb:
                print(c["label"], c["status"], name, m, "err", pb.get("err"), "n_ok", pb.get("n_ok"), "reason", pb.get("reason"))
