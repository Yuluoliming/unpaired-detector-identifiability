# -*- coding: utf-8 -*-
import json,csv
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
for r in d["results"]:
    if 498<=r["line"]<=506: print(r["line"],r["quantity"],r["text"],r["status"])
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline="")))
print("first N8 csv",[ (r["occ_id"],r["line"],r["text"]) for r in rows if 418<=int(r["occ_id"].split("_")[1])<=420])
