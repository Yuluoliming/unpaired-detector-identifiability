# -*- coding: utf-8 -*-
import json,os,re
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_scored.json",encoding="utf-8"))
seen={}
for x in d:
    if x["key"] not in seen: seen[x["key"]]=x
for th,pat in json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/_picks5.json",encoding="utf-8")):
    rx=re.compile(re.escape(pat),re.I)
    hits=[v for v in seen.values() if rx.search(v["item"]["title"])]
    hits.sort(key=lambda v:(0 if v["item"].get("abstract") else 1, 0 if v["key"].startswith("arx:") else 1))
    print("\n##",pat,len(hits))
    for v in hits[:2]:
        it=v["item"]; print(v["key"],"|",it.get("year"),"|",it.get("journal"),"|",it["title"][:100]); print("  ",(it.get("abstract") or "")[:300].replace("\n"," "))
