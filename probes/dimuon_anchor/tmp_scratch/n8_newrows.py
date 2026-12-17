# -*- coding: utf-8 -*-
import csv
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8")))
for r in rows[-16:]: print(r["occ_id"],r["line"],repr(r["section"]),repr(r["subsection"]),r["env"],r["text"])
