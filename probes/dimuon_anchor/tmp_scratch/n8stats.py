# -*- coding: utf-8 -*-
import json,csv,collections
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
rows={r["occ_id"]:r for r in csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline=""))}
cnt=collections.Counter()
for r in d["results"]:
    ln=int(rows[r["occ_id"]]["line"]) if r["occ_id"] in rows else 0
    if 503<=ln<=648: cnt[r["status"]]+=1
print("N8",cnt)
print("totals",d["counts"])
print("paper_sha",d["paper_sha256"][:16])
