import sys, os, json, time
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t4c_k6_common as K
import t4c_k6_run as R
K.set_bias_suffix("_interim")
t0=time.time()
rec = R.run_k6_state("jpsi", use_cache=True, bootstrap=3)
print("wall", round(time.time()-t0,1), "status", rec.get("status"))
print("cell_statuses", rec["summary"]["cell_status_counts"])
print("boot_available", rec["summary"].get("paired_boot_available"))
for c in rec["cells"]:
    if c.get("paired_boot"):
        print(c["label"], "status", c["status"], "bootA_mu", c["paired_boot"]["models"]["modelA"]["mu"], "bootA_sigma", c["paired_boot"]["models"]["modelA"]["sigma"])
