# -*- coding: utf-8 -*-
"""Split the 400-record candidate pool into 4 L4 scoring slices."""
import json, os, csv
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pool = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw", "candid_pool.json"), encoding="utf-8"))
pool.sort(key=lambda r: r["pid"])
N = 4
parts = [[] for _ in range(N)]
for i, r in enumerate(pool):
    parts[i % N].append({"pid": r["pid"], "arxiv": r["arxiv_id"], "title": r["title"],
                         "abstract": r["abstract"], "category": r["primary_category"],
                         "year": (r["published"] or "")[:4], "journal_ref": r.get("journal_ref", ""),
                         "authors": r.get("authors", [])[:3], "is_seed": bool(r.get("is_seed")),
                         "source": r.get("source", "")})
for i, p in enumerate(parts):
    with open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw", "l4_part%d.json" % (i + 1)), "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=1)
    print("part%d: %d records, pids %s..%s" % (i + 1, len(p), p[0]["pid"], p[-1]["pid"]))
