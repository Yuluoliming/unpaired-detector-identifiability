# -*- coding: utf-8 -*-
import json
from pathlib import Path
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_uncertainties.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_sim_gate.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/forward_validation.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_closure.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_with_statistics.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_closure_summary.json"]:
    print("\n=====",p)
    d=json.loads(Path(p).read_text(encoding="utf-8"))
    def walk(x,pre="",dep=0):
        if dep>3: return
        if isinstance(x,dict):
            for k,v in x.items():
                kk=pre+"/"+str(k)
                if isinstance(v,(dict,list)):
                    print(kk,type(v).__name__,len(v))
                    walk(v,kk,dep+1)
                else:
                    print(kk,"=",repr(v)[:160])
        elif isinstance(x,list):
            if x and isinstance(x[0],dict):
                print(pre,"[0] keys",list(x[0].keys()))
                walk(x[0],pre+"[0]",dep+1)
            elif x: print(pre,"[0]",repr(x[0])[:160])
    walk(d)
