# -*- coding: utf-8 -*-
import os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tot=[]
for k in range(1,9):
    p=os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit","raw","l5_ann_%d.md"%k)
    if not os.path.exists(p): print(k,"MISSING"); continue
    t=open(p,encoding="utf-8").read()
    pids=re.findall(r"^###\s+(P\d{3})",t,flags=re.M)
    print(k, len(t), "chars", len(pids), pids)
    tot+=pids
print("total", len(tot), "unique", len(set(tot)))
