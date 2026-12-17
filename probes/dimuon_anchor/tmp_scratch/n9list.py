# -*- coding: utf-8 -*-
import csv
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline="")))
sel=[r for r in rows if 649<=int(r["line"])<=754]
print(len(sel))
for r in sel:
    print(r["occ_id"],r["line"],repr(r["text"]),"|",r["context"][:100])
