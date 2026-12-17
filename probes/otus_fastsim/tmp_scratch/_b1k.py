# -*- coding: utf-8 -*-
import json,os
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
b=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b1_results.json",encoding="utf-8"))
for k in ["1206.4071","1612.00796","1501.07668"]:
    x=b["arxiv"].get(k)
    if x: print("\n##",k); print(json.dumps({kk:x.get(kk) for kk in ["title","authors","published","journal_ref","doi","primary_category"]},ensure_ascii=False)[:800]); print("ABS:",(x.get("abstract") or "")[:500])
print("\n## k2"); print(json.dumps(b["k2"],ensure_ascii=False)[:900])
for k in ["crossref_k7","crossref_k8"]:
    print("\n##",k); print(json.dumps(b[k],ensure_ascii=False)[:700])
