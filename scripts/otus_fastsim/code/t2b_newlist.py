# -*- coding: utf-8 -*-
import json,re,csv,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
def nt(t):
    t=t.lower(); t=re.sub(r"\\$[^$]*\\$"," ",t); t=re.sub(r"[^a-z0-9]+"," ",t); return " ".join(t.split())
old=[]
with open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog.csv",encoding="utf-8-sig") as f:
    for row in csv.DictReader(f): old.append(row)
oldarx={r["arXiv"].split("v")[0] for r in old if r.get("arXiv")}
oldttl={nt(r["标题"]) for r in old}
data=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_scored.json",encoding="utf-8"))
def oldhit(it):
    if it.get("arxiv") and it["arxiv"].split("v")[0] in oldarx: return True
    if it.get("src")=="arxiv" and str(it.get("id","")).replace(".","").isdigit() and it["id"].split("v")[0] in oldarx: return True
    return nt(it["title"]) in oldttl
new=[x for x in data if not oldhit(x["item"])]
lines=[]
for x in sorted(new,key=lambda z:(-z["score"],str(z["item"].get("year") or ""))):
    it=x["item"]
    lines.append("%d|%s|%s|%s" % (x["score"],it.get("year"),it["title"][:100],",".join(sorted(set(it["themes"])))[:20]))
open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/score_titles.txt","w",encoding="utf-8").write("\n".join(lines))
print("new",len(new),"lines",len(lines))
