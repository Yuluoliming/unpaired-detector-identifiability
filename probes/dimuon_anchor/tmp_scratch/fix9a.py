# -*- coding: utf-8 -*-
import json,statistics
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_apT_eta.json",encoding="utf-8"))
print(list(d.keys()))
for k,v in d.items():
    if isinstance(v,dict): print(k,list(v.keys())[:12])
w=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_anchor_widths.json",encoding="utf-8"))
for i in (0,2):
    ss=sorted(a["sigma_MeV"] for a in w["runs"][i]["anchors"])
    print(i,"median",statistics.median(ss),"mean",statistics.mean(ss),"mid",ss[5],ss[6])
