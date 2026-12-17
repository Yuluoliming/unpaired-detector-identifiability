# -*- coding: utf-8 -*-
import csv,io
rows=list(csv.DictReader(io.open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog_t2b.csv",encoding="utf-8-sig")))
for r in rows:
    t=r["标题"].lower()
    if any(k in t for k in ["curvature","lhc b","lhcb","de/dx","refining fast","flashsim","pseudomass","momentum scale"]):
        print(r["编号"],"|",r["标题"],"|",r["年份"],"|",r["期刊或会议"],"|",r["arXiv"],"|",r["所属主题"])
print("---- old catalog matches")
rows2=list(csv.DictReader(io.open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog.csv",encoding="utf-8-sig")))
for r in rows2:
    t=r["标题"].lower()
    if any(k in t for k in ["curvature","momentum scale","de/dx","muon momentum"]):
        print(r["编号"],"|",r["标题"],"|",r["年份"],"|",r["期刊或会议"],"|",r["arXiv"])
