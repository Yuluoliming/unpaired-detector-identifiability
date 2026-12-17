import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4b_g5_partial.json", encoding="utf-8"))
print(json.dumps(d["definitions"], ensure_ascii=False, indent=1))
for st, v in d["states"].items():
    print("==", st)
    for var, rec in v["kinematics"].items():
        print(f"{var:10s} nf={rec['n_fsr']:7d} nn={rec['n_nofsr']:7d} KS={rec['ks']:.5f} p={rec['pvalue']:.3g} ratio={rec['median_ratio_fsr_over_nofsr']:.6f}")
