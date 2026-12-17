import json, os
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G5_fsr_selfcheck.json"
d = json.load(open(p, encoding="utf-8"))
print("keys", list(d), "size", os.path.getsize(p))
print("max_kin", json.dumps(d.get("max_kinematic_ks")))
for st, v in d["states"].items():
    print("==", st, "nfsr/nofsr", v.get("kinematics", {}).get("m", {}).get("n_fsr"), v.get("kinematics", {}).get("m", {}).get("n_nofsr"))
    for var, rec in v["kinematics"].items():
        print(f"  {var:10s} KS={rec['ks']:.5f} p={rec['pvalue']:.3g} ratio={rec['median_ratio_fsr_over_nofsr']:.4f}")
print("tail", json.dumps(d.get("ups1s_mass_tail", {}).get("fsr_v1_ups1s"), ensure_ascii=False))
print("verdicts", json.dumps({k: v.get("verdict") for k, v in d["states"].items()}))
