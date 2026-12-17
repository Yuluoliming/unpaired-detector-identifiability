# -*- coding: utf-8 -*-
import json,glob,os
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_anchor_widths.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain_multiseed.json"]:
    d=json.load(open(f,encoding="utf-8")); print("==",f); print(json.dumps(d,ensure_ascii=False)[:2200])
for f in glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*truth*.json")+glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*slope*.json"):
    print("FILE",f,os.path.getsize(f))
