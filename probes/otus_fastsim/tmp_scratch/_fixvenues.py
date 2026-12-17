# -*- coding: utf-8 -*-
import csv,io
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/venues.csv"
rows=list(csv.DictReader(io.open(p,encoding="utf-8-sig")))
manual={"P018":"2785026","K2":"1429936","P419":"3065255"}
for r in rows:
    if r["编号"] in manual:
        r["INSPIRE记录号"]=manual[r["编号"]]
        if r["编号"]=="P419": r["数据来源"]="INSPIRE recid 3065255（题名/期刊核对）"
with io.open(p,"w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("updated",len(rows))
