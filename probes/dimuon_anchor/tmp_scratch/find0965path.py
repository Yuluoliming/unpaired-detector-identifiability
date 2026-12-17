# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json",encoding="utf-8"))
def find(x,path=""):
    if isinstance(x,dict):
        for k,v in x.items(): find(v,path+"/"+k)
    elif isinstance(x,list):
        if 0.9656040911151537 in x:
            print(path, x.index(0.9656040911151537), len(x))
    else:
        if x==0.9656040911151537: print(path,x)
find(d)
print(list(d.keys()))
