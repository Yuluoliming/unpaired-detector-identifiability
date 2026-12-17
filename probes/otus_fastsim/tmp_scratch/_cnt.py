# -*- coding: utf-8 -*-
import csv,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog_t2b.csv",encoding="utf-8-sig")))
print("rows",len(rows),"no_arxiv",sum(1 for r in rows if not r["arXiv"]),"no_journal",sum(1 for r in rows if not r["期刊或会议"]),"no_cat",sum(1 for r in rows if not r["类别"]))
for r in rows:
    if not r["arXiv"]: print(r["编号"],"|",r["标题"][:60],"|",r["期刊或会议"][:40])
