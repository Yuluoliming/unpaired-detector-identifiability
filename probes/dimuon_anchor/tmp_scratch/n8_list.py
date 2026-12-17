# -*- coding: utf-8 -*-
import csv
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8")))
for r in rows:
    oid=int(r["occ_id"].split("_")[1])
    if 418<=oid<=614 and (oid<=481 or oid>=583):
        print(r["occ_id"],r["line"],r["env"],repr(r["text"]),"|",r["context"][:110])
