# -*- coding: utf-8 -*-
import csv
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline="")))
sel=[r for r in rows if 503<=int(r["line"])<=648]
print(len(sel),sel[0]["occ_id"],sel[-1]["occ_id"],sel[-1]["line"])
# verify map coverage
import json
m=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_map.json",encoding="utf-8")); m.update(json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n5n6_supp.json",encoding="utf-8")))
miss=[r["occ_id"] for r in sel if r["occ_id"] not in m]
print("mapped",len(sel)-len(miss),"missing",len(miss),miss[:20])
