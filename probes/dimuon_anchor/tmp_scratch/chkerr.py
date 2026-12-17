# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
for r in d["occurrences"]:
    if r["status"] in ("MISMATCH","SOURCE_ERROR","UNSOURCED"):
        print(r["occ_id"],r["line"],r["status"],r.get("quantity"),"|",r.get("detail"))
