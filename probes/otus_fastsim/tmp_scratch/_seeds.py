# -*- coding: utf-8 -*-
import csv,io
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/seeds_t2b.csv","C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/seeds.csv"]:
    print("##",f)
    rows=list(csv.DictReader(io.open(f,encoding="utf-8-sig")))
    print(list(rows[0].keys())); 
    for r in rows[:3]: print(r)
