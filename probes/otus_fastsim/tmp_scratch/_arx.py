# -*- coding: utf-8 -*-
import os,sys,json
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program"); sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t2b_api as A
r=A.lit_api.arxiv_by_id(["2503.22804"],tag="b5_codeb")
for e in r["entries"]:
    print(e["arxiv_id"],e["title"]); print(e.get("abstract")); print(e.get("journal_ref"))
