# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_apT_eta.json",encoding="utf-8"))
def walk(x,p=""):
    if isinstance(x,dict):
        for k,v in x.items(): walk(v,p+"/"+str(k))
    elif isinstance(x,list):
        for i,v in enumerate(x): walk(v,p+"/%d"%i)
    else:
        if isinstance(x,(int,float)) and (abs(x-20.56750387199074)<1e-9 or abs(x-23.613677503266274)<1e-9): print(p,x)
walk(d)
