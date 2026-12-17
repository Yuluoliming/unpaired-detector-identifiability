# -*- coding: utf-8 -*-
import csv
rows=[r for r in csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8")) if r["section"]=="Where the calibration stops"]
out=[]
for r in rows:
    out.append(r["occ_id"][4:]+" "+r["line"]+" "+r["text"]+" | "+r["context"][:70].replace("\n"," "))
open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n10_inv.txt","w",encoding="utf-8").write("\n".join(out))
print(len(out))
for x in out[:60]: print(x)
