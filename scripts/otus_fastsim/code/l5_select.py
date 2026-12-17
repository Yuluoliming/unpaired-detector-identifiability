# -*- coding: utf-8 -*-
"""Pick the L5 core set: all relevance-3, plus up to 10 relevance-2 that carry a method we need."""
import csv, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
pool = {r["pid"]: r for r in json.load(open(R("lit", "raw", "candid_pool.json"), encoding="utf-8"))}
rows = list(csv.DictReader(open(R("lit", "catalog.csv"), encoding="utf-8-sig")))
for r in rows:
    r["rel"] = int(r["相关度"])

three = [r for r in rows if r["rel"] == 3]
two = [r for r in rows if r["rel"] == 2]

# rel-2 bonus: methods we actually need (C4 conditional generation, C5 heavy tails,
# C1 fast sim of muon/track, C7 validation), plus the project seeds.
KEY = ("heavy-tail", "heavy tail", "conditional", "importance sampl", "density ratio",
       "normalizing flow", "diffusion", "flow matching", "unfolding", "calibration",
       "two-sample", "classifier", "reweight", "moments", "constraint")
def bonus(r):
    t = (r["标题"] + " " + r["一句话结论"]).lower()
    b = sum(1.5 for k in KEY if k in t)
    b += 1.0 * sum(1 for c in ("C4", "C5", "C1", "C7") if c in r["所属主题"])
    if pool[r["编号"]].get("is_seed"):
        b += 5.0
    return b

two.sort(key=lambda r: -bonus(r))
take2 = min(10, max(0, 40 - len(three)))
core = three + two[:take2]
core.sort(key=lambda r: r["编号"])

spec = [{"pid": r["编号"], "arxiv": r["arXiv"]} for r in core]
json.dump(spec, open(R("tmp", "l5_spec.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(core, open(R("lit", "raw", "l5_selected.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("rel3:", len(three), "rel2 taken:", take2, "core:", len(core))
for r in core:
    print("  %s rel=%d %-8s %s" % (r["编号"], r["rel"], r["所属主题"], r["标题"][:70]))
