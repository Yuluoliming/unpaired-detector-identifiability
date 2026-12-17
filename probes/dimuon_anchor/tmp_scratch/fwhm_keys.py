# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json",encoding="utf-8"))
def walk(x,pre="",depth=0):
    if isinstance(x,dict):
        for k,v in x.items():
            print(pre+k, type(v).__name__)
            if depth<2 and isinstance(v,(dict,list)): walk(v,pre+"  ",depth+1)
    elif isinstance(x,list):
        print(pre+"list len",len(x))
        if x and depth<2: walk(x[0],pre+"  ",depth+1)
walk(d)
