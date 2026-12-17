# -*- coding: utf-8 -*-
import csv
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline="")))
for r in rows:
    if 583<=int(r["occ_id"].split("_")[1])<=614:
        print(r["occ_id"],r["line"],repr(r["text"]),r["section"],"|",r["context"][:100])
