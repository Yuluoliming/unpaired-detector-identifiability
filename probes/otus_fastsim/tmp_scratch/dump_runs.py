
import json
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_speed.json","C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/s6_speed_rerun1.json"]:
    o=json.load(open(p,encoding="utf-8"))
    print(p)
    for name,m in o["models"].items():
        print(" ", name, "runs", m["ort_cpu"]["runs_s"], "median", round(m["ort_cpu"]["median_s"],4), "mu/s", round(m["ort_cpu"]["mu_per_s"],0))
    lt=[x["busy_pct"] for x in o["load_trace"]]
    print("  load_trace:", lt)
