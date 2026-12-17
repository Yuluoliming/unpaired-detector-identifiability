# -*- coding: utf-8 -*-
import json, os, collections, csv
log=[json.loads(l) for l in open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","raw","query_log.jsonl"),encoding="utf-8") if l.strip()]
print("log_total", len(log))
print("by_kind", collections.Counter(x.get("kind") for x in log))
q2=json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","raw","l2_queries.json"),encoding="utf-8"))
print("l2_groups", len(q2) if isinstance(q2,list) else type(q2).__name__, (collections.Counter(x.get("topic") for x in q2) if isinstance(q2,list) else ""))
rows=list(csv.DictReader(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","catalog.csv"),encoding="utf-8-sig")))
rel=collections.Counter(r["相关度"] for r in rows)
print("rel>=1", sum(v for k,v in rel.items() if k in {"1","2","3"}))
sel=json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","raw","l5_selected.json"),encoding="utf-8"))
core=set(x["编号"] for x in sel)
print("core", len(core))
# per-topic rel3 pids
topics=["C1","C2","C3","C4","C5","C6","C7"]
for t in topics:
    ps=[r["编号"] for r in rows if r["相关度"]=="3" and t in r["所属主题"].split(",")]
    cps=[p for p in ps if p in core]
    print(t, "rel3", len(ps), "core", len(cps), ps)
# top by year for context
# merge_stats
ms=json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","raw","merge_stats.json"),encoding="utf-8")) if os.path.exists(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","raw","merge_stats.json")) else {}
print("merge_stats_keys", list(ms.keys())[:12])
print(json.dumps({k:v for k,v in ms.items() if not isinstance(v,(list,dict))}, ensure_ascii=False)[:800])

