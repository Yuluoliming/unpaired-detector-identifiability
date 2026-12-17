# -*- coding: utf-8 -*-
import csv,os,re
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
def norm(s): return re.sub(r"[^a-z0-9]+","",(s or "").lower())
old={norm(r["标题"]):r for r in csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog.csv",encoding="utf-8-sig"))}
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog_t2b.csv",encoding="utf-8-sig")))
for r in rows:
    if r["arXiv"] and r["期刊或会议"]: continue
    h=old.get(norm(r["标题"]))
    if h: print(r["编号"],"->",h["编号"],"| A",h["arXiv"],"| J",h["期刊或会议"][:50])
