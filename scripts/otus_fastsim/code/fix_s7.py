# -*- coding: utf-8 -*-
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api
p = r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\seeds_raw.json"
seeds = json.load(open(p, encoding="utf-8"))
s7 = seeds["S7"]["seed"]
if not s7.get("arxiv"):
    parsed = api.arxiv_by_id(["1208.3710"], tag="s7fix", refresh=True)
    rec = parsed["entries"][0]
    s7["arxiv"] = "1208.3710"
    s7["arxiv_record"] = rec
    json.dump(seeds, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("patched S7:", rec["title"], "|", rec["journal_ref"], "|", rec["primary_category"], "| abstract chars", len(rec["abstract"]))
else:
    print("S7 already has arxiv", s7["arxiv"])
