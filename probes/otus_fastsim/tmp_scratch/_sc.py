# -*- coding: utf-8 -*-
import json,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_scored.json",encoding="utf-8"))
print(type(d), len(d))
if isinstance(d,dict):
    k=list(d)[:2]; print(k); print(json.dumps(d[k[0]],ensure_ascii=False)[:600])
else:
    print(json.dumps(d[:2],ensure_ascii=False)[:600])
