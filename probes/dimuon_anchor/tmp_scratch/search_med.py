# -*- coding: utf-8 -*-
import json,glob,os
for p in glob.glob("results/**/*.json",recursive=True):
    try: s=open(p,encoding="utf-8").read()
    except: continue
    for pat in ["1.010","1.0144","0.9988","0.9785"]:
        if pat in s:
            print(p,pat)
            break
