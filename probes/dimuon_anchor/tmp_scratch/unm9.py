# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
for r in d["results"]:
    if r["status"]=="UNMAPPED" and r["section"]=="Closure and its limits": print(r)
print(d["unmapped"][:5] if isinstance(d["unmapped"],list) else d["unmapped"])
