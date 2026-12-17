# -*- coding: utf-8 -*-
import csv, json, os, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","catalog.csv"), encoding="utf-8-sig")))
core = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch\l5_spec.json"), encoding="utf-8"))
corep = [c["pid"] for c in core["papers"]] if isinstance(core, dict) else [c["pid"] for c in core]
print("core n", len(corep))
by = {r["编号"]: r for r in rows}
meta = [{"pid": p, "title": by[p]["标题"], "author": by[p]["第一作者"], "year": by[p]["年份"],
         "venue": by[p]["期刊或会议"], "rel": by[p]["相关度"], "topics": by[p]["所属主题"],
         "arxiv": by[p]["arXiv"], "obj": by[p]["对象"]} for p in corep]
json.dump(meta, open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch\core_meta.json"),"w",encoding="utf-8"), ensure_ascii=False, indent=1)
for m in meta: print("%s %s %s %s rel=%s %s" % (m["pid"], m["year"], m["author"][:16], m["title"][:58], m["rel"], m["topics"]))
lg = [json.loads(l) for l in open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","raw","query_log.jsonl"), encoding="utf-8")]
c = collections.Counter(x.get("kind") for x in lg)
print("query_log total", len(lg), dict(c))
