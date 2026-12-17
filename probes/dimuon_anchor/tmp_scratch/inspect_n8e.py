# -*- coding: utf-8 -*-
import json
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_era_numbers.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_summary.json"]:
    print("\n=====",p)
    d=json.load(open(p,encoding="utf-8"))
    def walk(x,pre="",dep=0):
        if dep>3: return
        if isinstance(x,dict):
            for k,v in x.items():
                kk=pre+"/"+str(k)
                if isinstance(v,(dict,list)):
                    print(kk,type(v).__name__,len(v))
                    walk(v,kk,dep+1)
                else: print(kk,"=",repr(v)[:160])
        elif isinstance(x,list) and x and isinstance(x[0],dict):
            print(pre,"[0] keys",list(x[0].keys()))
            walk(x[0],pre+"[0]",dep+1)
    walk(d)
