# -*- coding: utf-8 -*-
import json,csv
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
rows={r["occ_id"]:r for r in csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline=""))}
bad=[(r["occ_id"],rows[r["occ_id"]]["line"],r["section"]) for r in d["unmapped"] if 503<=int(rows[r["occ_id"]]["line"])<=648]
print("N8-range unmapped",len(bad),bad[:10])
print("unmapped by section after N8",{k:sum(1 for r in d["unmapped"] if r["section"]==k) for k in set(r["section"] for r in d["unmapped"])})
