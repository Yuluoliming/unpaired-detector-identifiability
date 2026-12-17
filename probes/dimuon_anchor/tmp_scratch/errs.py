# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
print(type(d), list(d)[:10])
recs=d.get("occurrences") or d.get("records") or []
print(len(recs))
for r in recs:
    if r.get("status")=="SOURCE_ERROR":
        print(r.get("occ_id"), r.get("quantity"), r.get("detail"))
