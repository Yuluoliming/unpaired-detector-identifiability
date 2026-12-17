# -*- coding: utf-8 -*-
import json
def walk(x,path=""):
    if isinstance(x,dict):
        for k,v in x.items():
            walk(v,path+"/"+str(k))
    elif isinstance(x,list):
        for i,v in enumerate(x[:200]):
            walk(v,path+"/%d"%i)
    else:
        if isinstance(x,(int,float)) and abs(float(x)) in (20.57,23.61) or (isinstance(x,str) and x in ("20.57","23.61")):
            print(path,x)
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_apT_eta.json",encoding="utf-8"))
walk(d)
