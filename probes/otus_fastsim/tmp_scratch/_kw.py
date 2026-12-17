# -*- coding: utf-8 -*-
import json,os,re
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_scored.json",encoding="utf-8"))
seen={}
for x in d:
    if x["key"] not in seen: seen[x["key"]]=x
def show(name,pat,limit=40):
    rx=re.compile(pat,re.I); hits=[v for v in seen.values() if rx.search(v["item"]["title"])]
    print("\n###",name,len(hits))
    for v in hits[:limit]:
        it=v["item"]; print(str(it.get("year")),"|",v["key"][:30],"|",v["score"],"|",it["title"][:100])
show("sloppiness",r"slopp|identifiab|fisher|effective dimension|singular learning|information geometry|catastrophic|continual|prior")
show("benchmark",r"benchmark|challenge")
show("smear",r"smear|recast|parametr")
show("dimuon",r"dimuon|di-muon|j/psi|upsilon|z boson mass|w boson mass")
show("muon fast",r"fast.{0,20}muon|muon.{0,20}fast|muon.{0,15}simulation")
