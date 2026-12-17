# -*- coding: utf-8 -*-
import csv
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline="")))
for r in rows:
    n=int(r["occ_id"].split("_")[1])
    if 482<=n<=547:
        print(r["occ_id"],r["line"],repr(r["text"]),"|",r["context"][:110])
