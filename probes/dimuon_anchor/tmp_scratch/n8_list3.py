# -*- coding: utf-8 -*-
import csv
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline="")))
for r in rows:
    n=int(r["occ_id"].split("_")[1])
    if 418<=n<=481 or 583<=n<=614:
        print(r["occ_id"],r["line"],repr(r["text"]),"|",r["context"][:95])
