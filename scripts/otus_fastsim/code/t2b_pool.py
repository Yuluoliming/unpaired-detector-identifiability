# -*- coding: utf-8 -*-
import json, re, os, csv
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
def norm_title(t):
    t=t.lower()
    t=re.sub(r"\\$[^$]*\\$"," ",t)
    t=re.sub(r"[^a-z0-9]+"," ",t)
    return " ".join(t.split())
def key(it):
    if it.get("arxiv"): return "arx:"+it["arxiv"].split("v")[0]
    if it.get("doi"): return "doi:"+it["doi"].lower()
    if it.get("src")=="arxiv" and it.get("id") and not str(it["id"]).isdigit(): return "arx:"+str(it["id"]).split("v")[0]
    if it.get("src")=="inspire" and it.get("id"): return "ins:"+str(it["id"])
    return "ttl:"+norm_title(it["title"])
pool={}
b2=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2_results.json",encoding="utf-8"))
for th,d in b2.items():
    for it in d["items"]:
        k=key(it); it=dict(it)
        if k not in pool:
            it["themes"]=[th]; it["queries"]=[it["q"]]; pool[k]=it
        else:
            pool[k].setdefault("themes",[]).append(th); pool[k].setdefault("queries",[]).append(it["q"])
            if not pool[k].get("abstract") and it.get("abstract"): pool[k]["abstract"]=it["abstract"]
supp=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2_supp.json",encoding="utf-8"))
for d in supp:
    for it in d["items"]:
        k=key(it); it=dict(it)
        if k not in pool:
            it["themes"]=[it["theme"]]; it["queries"]=[it["q"]]; pool[k]=it
        else:
            pool[k].setdefault("themes",[]).append(it["theme"]); pool[k].setdefault("queries",[]).append(it["q"])
            if not pool[k].get("abstract") and it.get("abstract"): pool[k]["abstract"]=it["abstract"]
b3=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b3_citations.json",encoding="utf-8"))
for name,d in b3.items():
    for it in d["items"]:
        k=key(it); it=dict(it)
        if k not in pool:
            it["themes"]=["B3:"+name]; it["queries"]=["cites:"+name]; pool[k]=it
        else:
            pool[k].setdefault("themes",[]).append("B3:"+name)
print("pool unique:",len(pool))
from collections import Counter
c=Counter()
for k,it in pool.items():
    c[",".join(sorted(set(it["themes"])))]+=1
for k,v in c.most_common(20): print(v,k)
# existing T2 keys
old=set()
with open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog.csv",encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        if row.get("arXiv"): old.add("arx:"+row["arXiv"].strip())
        old.add("ttl:"+norm_title(row["标题"]))
print("old titles:",len(old))
new=[it for k,it in pool.items() if k not in old and ("ttl:"+norm_title(it["title"])) not in old]
print("new (excluding T2):",len(new))
json.dump({k:it for k,it in pool.items()},open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_pool.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
