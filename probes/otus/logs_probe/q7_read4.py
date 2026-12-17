import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/staged_calibration/results.json", encoding="utf-8"))
s = d["supplementary_diagnosis"]
print("paired_only_from_marginal_optimum_all:", json.dumps(s["paired_only_from_marginal_optimum_all"], indent=1))
print("statement:", s.get("statement"))
print("\nstaged pooled values per arm/N (std_z):")
for arm in d["staged"]:
    for n in d["staged"][arm]:
        blk = d["staged"][arm][n]
        print(" ", arm, n, "pooled_std_z", round(blk.get("pooled_std_z", float("nan")),4), "range", blk.get("pooled_std_z_seed_range"))
