# -*- coding: utf-8 -*-
import json,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
out=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/_picked.json",encoding="utf-8"))
for i,x in enumerate(out):
    if x.get("MISSING"): continue
    if i>40: break
    print("\n[%d] %s | %s | %s"%(i,x["theme"],x["year"],x["journal"] or ""))
    print(x["title"])
    print((x["abstract"] or "").replace("\n"," ")[:400])
