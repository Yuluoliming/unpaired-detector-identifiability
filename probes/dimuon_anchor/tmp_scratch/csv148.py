# -*- coding: utf-8 -*-
import csv
for r in csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8")):
    if r["line"]=="687" or "14.8" in r["text"]:
        print(r["occ_id"],repr(r["text"]),r["context"][:100])
