# -*- coding: utf-8 -*-
import json,collections
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
# map results by line+quantity? results lack occ_id; use CSVs and occurrence order? easier use map order/indices not in results.
# Count all mapped N9 IDs from occurrences via anchors is hard; instead count statuses for line range 649-739 plus anchor text.
c=collections.Counter()
for r in d["results"]:
    if r["section"]=="Closure and its limits" and (r["line"] or 0)>=649: c[r["status"]]+=1
print(c)
