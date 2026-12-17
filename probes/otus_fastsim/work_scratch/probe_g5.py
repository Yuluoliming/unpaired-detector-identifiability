import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4b_g5_partial.json"))
for s, e in d["states"].items():
    print("==", s, e.get("status"), "n_fsr", e["fsr"].get("n_rows"), "n_nofsr", e["nofsr"]["n_rows"])
    for k, b in e["kinematics"].items():
        print("  %-10s KS=%.5f p=%.3g med %.4f vs %.4f" % (k, b["ks"], b["pvalue"], b["fsr_quantiles"]["q50"], b["nofsr_quantiles"]["q50"]))
print("--- ups1s tail ---")
print(json.dumps(d["ups1s_mass_tail"], indent=1)[:2500])
