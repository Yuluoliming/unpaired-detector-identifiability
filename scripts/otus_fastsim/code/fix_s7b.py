# -*- coding: utf-8 -*-
import json
p = "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/seeds_raw.json"
s = json.load(open(p, encoding="utf-8"))
if "arxiv_record" not in s["S7"] and s["S7"]["seed"].get("arxiv_record"):
    s["S7"]["arxiv_record"] = s["S7"]["seed"]["arxiv_record"]
    json.dump(s, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("moved arxiv_record to top level")
else:
    print("ok", list(s["S7"].keys()))
