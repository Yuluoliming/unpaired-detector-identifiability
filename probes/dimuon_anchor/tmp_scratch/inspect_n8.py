# -*- coding: utf-8 -*-
import json
from pathlib import Path
def show(p, keys=None, maxd=3):
    d=json.loads(Path(p).read_text(encoding="utf-8"))
    print("\n===",p,"type",type(d).__name__)
    def walk(x,pre="",depth=0):
        if depth>maxd: return
        if isinstance(x,dict):
            for k,v in x.items():
                kk=pre+"/"+str(k)
                if keys and not any(s in kk for s in keys):
                    pass
                if isinstance(v,(dict,list)):
                    print(kk,type(v).__name__,len(v))
                    walk(v,kk,depth+1)
                else:
                    print(kk,"=",repr(v)[:120])
        elif isinstance(x,list):
            print(pre,"[list]",len(x))
            if x and isinstance(x[0],dict):
                print(pre,"[0] keys",list(x[0].keys()))
                walk(x[0],pre+"[0]",depth+1)
    walk(d)
show("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json",maxd=4)
