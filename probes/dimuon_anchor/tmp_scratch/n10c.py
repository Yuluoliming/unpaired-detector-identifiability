# -*- coding: utf-8 -*-
import json,glob,re
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",encoding="utf-8"))
print(json.dumps(d["paper_translation"],ensure_ascii=False)[3000:8000])
print("TRAIN12",json.dumps(d["training_cells_12"],ensure_ascii=False)[:1500])
print("JSPSI",json.dumps(d["jpsi_cells"],ensure_ascii=False)[:800])
for f in glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*.json"):
    try: t=open(f,encoding="utf-8").read()
    except: continue
    for x in ["638.5","906.6","1164.9","1.9--3.2","3.2 times","1.026,057","1026057"]:
        if x in t: print("HIT",f,x)
