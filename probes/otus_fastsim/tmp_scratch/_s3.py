# -*- coding: utf-8 -*-
import json,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_scored.json",encoding="utf-8"))
seen={}
for x in d:
    if x["key"] not in seen: seen[x["key"]]=x
s3=[v for v in seen.values() if v["score"]==3]
def yr(v):
    y=v["item"].get("year"); return str(y) if y is not None else "?"
for th in ["S1","S2","S4","S5",None]:
    sub=[v for v in s3 if v["item"].get("theme")==th]
    print("\n==== theme",th,len(sub))
    for v in sorted(sub,key=lambda z:yr(z)):
        it=v["item"]; print(yr(v),"|",v["key"][:26],"|",it["title"][:88],"|",v.get("why",""))
