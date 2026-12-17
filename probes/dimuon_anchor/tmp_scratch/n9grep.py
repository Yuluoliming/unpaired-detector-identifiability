# -*- coding: utf-8 -*-
import json,glob,os
hits={}
for f in glob.glob("results/**/*.json",recursive=True):
    try: s=open(f,encoding="utf-8").read()
    except: continue
    for v in ["20.57","23.61","14.8","19.6","21.9","24.4","1.114","1.05","1.21","0.124","0.028","0.87","1.22","390","0.33","1.7e-4","1.5e-4"]:
        if v in s: hits.setdefault(v,[]).append(f)
for k,v in hits.items(): print(k,len(v),v[:4])
