# -*- coding: utf-8 -*-
import json,statistics
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",encoding="utf-8"))
rows=d["regions"]["jpsi"]["rows"]
print("jpsi rows",len(rows),[ (r["ieta"],r["ipt"]) for r in rows])
train=[r for r in rows if r["ipt"] in (1,2,3)]
held=[r for r in rows if r["ipt"]==4]
print("train n",len(train),"median",statistics.median(r["ratio"] for r in train))
print("held jpsi",len(held),"median",statistics.median(r["ratio"] for r in held))
allout=held+d["regions"]["psi2s"]["rows"]+d["regions"]["ups1s"]["rows"]
print("out n",len(allout),"median",statistics.median(r["ratio"] for r in allout))
for reg in ["psi2s","ups1s"]:
    rs=d["regions"][reg]["rows"]
    print(reg,len(rs),"median",statistics.median(r["ratio"] for r in rs),[(r["ieta"],r["ipt"]) for r in rs if r["ratio"]>1.2])
