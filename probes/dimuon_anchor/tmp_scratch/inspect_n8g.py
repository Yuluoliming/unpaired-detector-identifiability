# -*- coding: utf-8 -*-
import json
from pathlib import Path
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q14_error_budget.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q14_covariance.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/tail_sweep.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_sweep.json"]:
    print("\n=====",p)
    try: d=json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception as e: print(e); continue
    def walk(x,pre="",dep=0):
        if dep>3: return
        if isinstance(x,dict):
            for k,v in x.items():
                kk=pre+"/"+str(k)
                if isinstance(v,(dict,list)):
                    print(kk,type(v).__name__,len(v))
                    walk(v,kk,dep+1)
                else: print(kk,"=",repr(v)[:140])
        elif isinstance(x,list) and x and isinstance(x[0],dict):
            print(pre,"[0] keys",list(x[0].keys()))
            walk(x[0],pre+"[0]",dep+1)
    walk(d)
