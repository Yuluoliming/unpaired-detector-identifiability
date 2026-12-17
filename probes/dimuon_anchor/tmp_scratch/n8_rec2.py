# -*- coding: utf-8 -*-
import csv
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline="")))
for r in rows:
    if r["occ_id"] in ("occ_1038","occ_1039","occ_1041","occ_1042","occ_1043","occ_1044","occ_1045","occ_1046","occ_1047"):
        print(r["occ_id"],r["line"],r["section"],"|",r["context"])
