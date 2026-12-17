# -*- coding: utf-8 -*-
import json,collections
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
cnt=collections.Counter()
for r in d["results"]:
    if 503<=r["line"]<=648: cnt[r["status"]]+=1
print("N8",cnt)
print("totals",d["counts"])
print("sha",d["paper_sha256"][:16],"nmap",d["n_map_occurrences"])
