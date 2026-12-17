# -*- coding: utf-8 -*-
import json,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
b=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b1_results.json",encoding="utf-8"))
print(type(b), list(b)[:10] if isinstance(b,dict) else len(b))
print(json.dumps(b,ensure_ascii=False)[:1500])
