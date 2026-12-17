
import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k56/regression_v1.json", encoding="utf-8"))
print(json.dumps(d["verdict"], ensure_ascii=False))
print(json.dumps(d["taskbook_label_check"], ensure_ascii=False, indent=1)[:2000])
for st, s in d["states"].items():
    for tier, t in s["tiers"].items():
        rows = t["comparison"]
        worst = max(rows, key=lambda r: max(r["mu"].get("rel_diff",0), r["sigma"].get("rel_diff",0)))
        print(st, tier, "n", t["mine"]["n_pairs_noFSR"], t["mine"]["n_pairs_FSR"],
              "status", t["mine"]["status"], "worst rel", worst["mu"].get("rel_diff"), worst["sigma"].get("rel_diff"))
