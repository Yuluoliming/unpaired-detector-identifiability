# -*- coding: utf-8 -*-
import csv,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog_t2b.csv",encoding="utf-8-sig")))
for r in rows:
    if not r["期刊或会议"] or not r["arXiv"] or not r["类别"]:
        print(r["编号"],"|",r["标题"][:55],"|J:",r["期刊或会议"][:35],"|A:",r["arXiv"],"|C:",r["类别"])
