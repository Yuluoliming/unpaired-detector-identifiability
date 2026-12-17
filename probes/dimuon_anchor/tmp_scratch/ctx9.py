# -*- coding: utf-8 -*-
import csv
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8")))
for hid in ["occ_0661","occ_0662","occ_0663","occ_0664","occ_0665","occ_0628","occ_0629","occ_0630","occ_0642","occ_0646","occ_0619","occ_0625","occ_0655","occ_0656"]:
    r=next(x for x in rows if x["occ_id"]==hid); print(hid,r["line"],"|",r["context"][:220])
