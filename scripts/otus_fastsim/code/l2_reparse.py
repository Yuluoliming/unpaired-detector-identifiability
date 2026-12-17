# -*- coding: utf-8 -*-
"""Re-parse the cached L2 XML responses with the corrected primary_category
reader (no network access; the cache under lit/raw/ is authoritative)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api

book = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\l2_queries.json", encoding="utf-8"))
merged = {}
for q in book:
    if "error" in q:
        continue
    data = open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw", q["raw"]), "rb").read()
    parsed = api.parse_arxiv(data)
    for rank, e in enumerate(parsed["entries"], 1):
        k = e["arxiv_id"]
        if k in merged:
            merged[k]["queries"].append(q["tag"])
            merged[k]["topics"].append(q["topic"])
            merged[k]["best_rank"] = min(merged[k]["best_rank"], rank)
        else:
            rec = dict(e); rec["queries"] = [q["tag"]]; rec["topics"] = [q["topic"]]
            rec["best_rank"] = rank
            merged[k] = rec
with open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\l2_merged.json", "w", encoding="utf-8") as f:
    json.dump(merged, f, ensure_ascii=False, indent=1)
print("re-parsed", len(book), "queries ->", len(merged), "unique records")
