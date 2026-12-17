import json
u2=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U2_generation.json", encoding="utf-8"))
S=u2["samples"]
hdr=["sample","group","state","qed","chains","n_events_planned","events_requested","events_generated","events_stored","anomaly_ratio","multi_hard_count","multi_hard_ratio","sumw","mean_weight","sigmaGen","sigmaErr","wall_clock_s"]
for k,v in S.items():
    print(k, {h: v.get(h) for h in hdr})
    print("   pt:", v.get("pt_bin_counts"), "counters:", v.get("counters"))
    print("   seeds:", v.get("seed_min"), v.get("seed_max"), "settings_sha256:", (v.get("settings_sha256") or "")[:12], "settings_file:", v.get("settings_file"))
print("totals:", json.dumps(u2["totals"], indent=1))
