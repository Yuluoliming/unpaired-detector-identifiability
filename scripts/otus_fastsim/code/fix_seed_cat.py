# -*- coding: utf-8 -*-
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api
p = r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\seeds_raw.json"
seeds = json.load(open(p, encoding="utf-8"))
fixed = []
for k, rec in seeds.items():
    ar = rec.get("arxiv_record")
    if rec["seed"].get("arxiv") and ar is not None and not ar.get("primary_category"):
        parsed = api.arxiv_by_id([rec["seed"]["arxiv"]], tag="fix_" + k, refresh=True)
        new = parsed["entries"][0]
        rec["arxiv_record"] = new
        fixed.append((k, rec["seed"]["arxiv"], new["primary_category"]))
json.dump(seeds, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("reparsed:", fixed)
