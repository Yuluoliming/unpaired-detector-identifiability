# -*- coding: utf-8 -*-
import json,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
b=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b1_results.json",encoding="utf-8"))
print(list(b["arxiv"].keys()))
print("\n K1 ins:"); print(json.dumps(b.get("k1_inspire"),ensure_ascii=False)[:1000])
for k in ["2412.13872","1206.4071","2309.15912","2309.06472"]:
    x=b["arxiv"].get(k)
    if x: print("\n",k,x["title"][:80],"| ABS:",(x.get("abstract") or "")[:300])
