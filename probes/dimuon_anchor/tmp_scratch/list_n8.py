# -*- coding: utf-8 -*-
import csv
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline="")))
last=None
for r in rows:
    key=(r["section"],r["subsection"])
    if key!=last:
        print("")
        print("###",key,"first line",r["line"])
        last=key
    if 490<=int(r["line"])<=660:
        print(r["occ_id"],r["line"],r["env"],repr(r["text"]),"|",r["context"][:110])
