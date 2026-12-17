# -*- coding: utf-8 -*-
import json,collections
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
c=collections.Counter()
for r in d["unmapped"]:
    c[r.get("section")]+=1
print(c)
# mismatches
print("--- mismatches")
for r in d["results"]:
    if r.get("status")=="MISMATCH":
        print(r.get("occ_id"),r.get("quantity"),r.get("paper"),r.get("source"),r.get("detail"))
