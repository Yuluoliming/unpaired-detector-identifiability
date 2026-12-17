# -*- coding: utf-8 -*-
import csv, json, os, collections
rows=list(csv.DictReader(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","catalog.csv"),encoding="utf-8-sig")))
sel=json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","raw","l5_selected.json"),encoding="utf-8"))
pids=[x["编号"] for x in sel]; byid={r["编号"]:r for r in rows}
def cnt(field, subset=None):
    c=collections.Counter()
    for r in rows:
        if subset is not None and r["相关度"] not in subset: continue
        for t in [x.strip() for x in r[field].replace(";",",").split(",") if x.strip()]: c[t]+=1
    return dict(sorted(c.items()))
print("topics_all", cnt("所属主题"))
print("topics_rel3", cnt("所属主题",{"3"}))
print("topics_rel2", cnt("所属主题",{"2"}))
print("code", cnt("是否公开代码"))
print("obj", cnt("对象"))
print("data", cnt("数据需求"))
print("rel2_core", [p for p in pids if byid[p]["相关度"]=="2"])
print("rel3_core_n", sum(1 for p in pids if byid[p]["相关度"]=="3"))

