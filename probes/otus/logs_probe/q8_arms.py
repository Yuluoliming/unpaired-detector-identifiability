import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/staged_replication/results.json", encoding="utf-8"))
print("arms keys:", list(d["arms"].keys()) if isinstance(d.get("arms"), dict) else type(d.get("arms")))
a = d["arms"]
for fam in ("f1_rng","f2_rng_perturbed"):
    print("--", fam, list(a.get(fam, {}).keys())[:6])
    for arm in a.get(fam, {}):
        print("   arm:", arm, "keys:", list(a[fam][arm].keys())[:6])
        for n in a[fam][arm]:
            blk = a[fam][arm][n]
            print("     ", n, "mean", blk.get("width_ratio_mean"), "range", blk.get("width_ratio_min"), blk.get("width_ratio_max"))
        break
