# -*- coding: utf-8 -*-
import json, os
HERE = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56"
d = json.load(open(os.path.join(HERE, "e2e_K6.json")))
r = d["resonances"]["jpsi"]
print("status", r["status"], "n_events", r["n_events_noFSR"], r["n_events_FSR"])
print("summary keys", list(r["summary"].keys()))
print(json.dumps({k: r["summary"][k] for k in ("cell_status_counts",)}, indent=1)[:800])
tot = 0
for c in r["cells"]:
    tot += c["n_noFSR"]
    print("%-5s %-14s n %5d/%5d neff %8.1f/%8.1f" % (c["label"], c["status"], c["n_noFSR"], c["n_FSR"], c["n_eff_noFSR"], c["n_eff_FSR"]))
print("sum n_noFSR over cells", tot)
print("pooled n", [p["n_pairs_noFSR"] for p in r["pooled"]], [p["n_pairs_FSR"] for p in r["pooled"]])
k5 = json.load(open(os.path.join(HERE, "e2e_K5.json")))["kinematics"]["jpsi"]
print("ks n", k5["n_biased"], k5["n_unbiased"])
