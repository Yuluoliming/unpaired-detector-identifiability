# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
for r in d["results"]:
    if r.get("status")=="SOURCE_ERROR":
        print(r.get("quantity"), repr(r.get("detail"))[:300])
