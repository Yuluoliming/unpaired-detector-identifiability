# -*- coding: utf-8 -*-
import json,os,re
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_scored.json",encoding="utf-8"))
seen={}
for x in d:
    if x["key"] not in seen: seen[x["key"]]=x
pats=["Parametrizing the Detector Response","FAMOS","Alignment of the ATLAS Inner Detector","Limitations of model-based experimental design","Search for the production of dark fermion","Angular distribution study for high mass"]
for pat in pats:
    hits=[v for v in seen.values() if pat.lower() in v["item"]["title"].lower()]
    print("\n##",pat)
    for v in hits[:3]:
        it=v["item"]; print(v["key"],"|",it.get("year"),"|",it.get("journal"),"|",it.get("authors",[])[:3],"|",it["title"][:90])
