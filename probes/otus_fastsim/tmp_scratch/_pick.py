# -*- coding: utf-8 -*-
import json,os,re,sys
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_scored.json",encoding="utf-8"))
seen={}
for x in d:
    if x["key"] not in seen: seen[x["key"]]=x
picks=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/_picks.json",encoding="utf-8"))
out=[]
for th,pat in picks:
    rx=re.compile(re.escape(pat),re.I)
    hits=[v for v in seen.values() if rx.search(v["item"]["title"])]
    # prefer arxiv with abstract
    hits.sort(key=lambda v:(0 if v["item"].get("abstract") else 1, 0 if v["key"].startswith("arx:") else 1))
    if not hits:
        out.append({"theme":th,"pat":pat,"MISSING":True})
    else:
        v=hits[0]; it=v["item"]
        out.append({"theme":th,"pat":pat,"key":v["key"],"id":it.get("id"),"title":it["title"],"year":it.get("year"),"journal":it.get("journal"),"doi":it.get("doi"),"abstract":(it.get("abstract") or "")[:420],"authors":it.get("authors")})
json.dump(out,open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/_picked.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("n",len(out),"missing",sum(1 for x in out if x.get("MISSING")))
for x in out:
    if x.get("MISSING"): print("MISSING",x["theme"],x["pat"])
