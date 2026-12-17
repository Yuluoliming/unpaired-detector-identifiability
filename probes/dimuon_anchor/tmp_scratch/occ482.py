# -*- coding: utf-8 -*-
import csv
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline="")))
sel=[r for r in rows if 482<=int(r["occ_id"].split("_")[1])<=547]
print(len(sel),sel[0]["line"],sel[-1]["line"])
for r in sel[:15]: print(r["occ_id"],r["line"],repr(r["text"]))
print("...")
for r in sel[-10:]: print(r["occ_id"],r["line"],repr(r["text"]))
