# -*- coding: utf-8 -*-
import csv
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv"
rows=list(csv.DictReader(open(p,encoding="utf-8",newline="")))
fix={
 "occ_1038":("Data, anchors and response model","A conditional density for the response"),
 "occ_1047":("Closure and its limits","Scoring against a measured floor"),
 "occ_1050":("Where the calibration stops","Kinematic coverage and the constructed truth"),
}
for r in rows:
    if r["occ_id"] in fix:
        r["section"],r["subsection"]=fix[r["occ_id"]]
with open(p,"w",encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["occ_id","line","section","subsection","env","text","value","context"]); w.writeheader(); w.writerows(rows)
print("fixed",len(fix))
