# -*- coding: utf-8 -*-
import json,os,re
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
pool=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_pool.json",encoding="utf-8"))
for k,it in pool.items():
    if "Muon Reconstruction Efficiency" in it.get("title",""):
        print(k, json.dumps(it,ensure_ascii=False)[:700])
