# -*- coding: utf-8 -*-
import json
from pathlib import Path
p="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"
d=json.loads(Path(p).read_text(encoding="utf-8"))
def walk(x,pre="",dep=0):
    if dep>3: return
    if isinstance(x,dict):
        for k,v in x.items():
            kk=pre+"/"+str(k)
            if isinstance(v,(dict,list)):
                print(kk,type(v).__name__,len(v))
                if isinstance(v,list) and v and isinstance(v[0],dict): print(kk,"[0] keys",list(v[0].keys()))
                walk(v,kk,dep+1)
            else: print(kk,"=",repr(v)[:140])
walk(d)
