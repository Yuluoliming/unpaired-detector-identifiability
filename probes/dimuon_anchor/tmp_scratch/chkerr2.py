# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
for r in d["results"]:
    if r["status"] in ("MISMATCH","SOURCE_ERROR","UNSOURCED"):
        print(r["occ_id"] if "occ_id" in r else "",r["line"],r["status"],r["quantity"],"|",r.get("detail"))
