# -*- coding: utf-8 -*-
import csv,io
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog_t2b.csv","C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog.csv"]:
    rows=list(csv.DictReader(io.open(f,encoding="utf-8-sig")))
    print("##",f,len(rows),list(rows[0].keys()))
    ids=("P418","P419","P420","P430") if "t2b" in f else ("P018","P040","P061","P173","P116","P002","P332")
    for r in rows:
        if r.get("编号") in ids:
            print(r.get("编号"),"|",r.get("标题"),"|",r.get("年份"),"|",r.get("期刊或会议"),"|",r.get("相关度"),"|",r.get("数据需求"),"|",r.get("arXiv"))
