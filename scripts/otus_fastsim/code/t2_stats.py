# -*- coding: utf-8 -*-
import csv, os, collections, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","catalog.csv"), encoding="utf-8-sig")))
rel = collections.Counter(r["相关度"] for r in rows)
top = collections.Counter()
for r in rows:
    for t in r["所属主题"].split(","):
        t=t.strip()
        if t: top[t]+=1
yr = collections.Counter(r["年份"] for r in rows)
dn = collections.Counter(r["数据需求"] for r in rows)
ob = collections.Counter(r["对象"] for r in rows)
code = collections.Counter(r["是否公开代码"] for r in rows)
print("rel", dict(rel))
print("topics", dict(sorted(top.items())))
print("years", dict(sorted(yr.items())))
print("data_need", dict(dn))
print("object", dict(ob))
print("code", dict(code))
# 3分按主题
r3 = [r for r in rows if r["相关度"]=="3"]
print("rel3 topics", dict(sorted(collections.Counter(t.strip() for r in r3 for t in r["所属主题"].split(",") if t.strip()).items())))
print("rel3 data_need", dict(collections.Counter(r["数据需求"] for r in r3)))
print("rel3 object", dict(collections.Counter(r["对象"] for r in r3)))
# 配对训练且对象级 μ/径迹/事件级 的 3分论文
print("--- rel3 pairs")
for r in sorted(r3, key=lambda x:x["编号"]):
    print(r["编号"], "|", r["数据需求"], "|", r["对象"], "|", r["标题"][:70])
