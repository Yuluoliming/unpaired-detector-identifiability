# -*- coding: utf-8 -*-
import csv,collections
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8",newline="")))
c=collections.Counter(r["section"] for r in rows)
print(c)
# list first/last occ in closure
cl=[r for r in rows if r["section"]=="Closure and its limits"]
print(len(cl),cl[0]["occ_id"],cl[0]["line"],cl[-1]["occ_id"],cl[-1]["line"])
