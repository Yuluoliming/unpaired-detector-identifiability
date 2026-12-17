# -*- coding: utf-8 -*-
import json,csv,os,re,difflib
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
old=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog.csv",encoding="utf-8-sig")))
def norm(s): return re.sub(r"[^a-z0-9]+","",(s or "").lower())
oldn={norm(r["标题"]):r for r in old}
oldar={r["arXiv"]:r for r in old if r["arXiv"]}
out=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/_picked.json",encoding="utf-8"))
for x in out:
    if x.get("MISSING"): continue
    hit=oldn.get(norm(x["title"]))
    if not hit and x.get("id") and x["id"] in oldar: hit=oldar[x["id"]]
    if hit: print("DUP",x["theme"],x["title"][:70],"->",hit["编号"],hit["相关度"])
