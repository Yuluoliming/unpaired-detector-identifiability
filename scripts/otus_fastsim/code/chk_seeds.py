# -*- coding: utf-8 -*-
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_api as api
pool = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\candid_pool.json", encoding="utf-8"))
by = {r["arxiv_id"]: r for r in pool}
seeds = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\seeds_raw.json", encoding="utf-8"))
for k, s in seeds.items():
    arx = s["seed"]["arxiv"] or "INSPIRE:2785026"
    r = by.get(arx)
    print("%-3s %-14s %-9s %s" % (k, arx, ("IN POOL " + r["pid"] + " " + r["primary_topic"] + " " + str(r["rank_score"])) if r else "MISSING", s["seed"]["key"]))
print("\ntotal", len(pool))
