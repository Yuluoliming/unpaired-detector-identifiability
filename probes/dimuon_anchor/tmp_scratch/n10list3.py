# -*- coding: utf-8 -*-
import csv
rows=[r for r in csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8")) if r["section"]=="Where the calibration stops"]
for r in rows:
    if int(r["occ_id"].split("_")[1])>=897: print(r["occ_id"],r["line"],r["env"],repr(r["text"]),"|",r["context"][:110])
