# -*- coding: utf-8 -*-
import json
from pathlib import Path
# 1) (3,4) slice
s=json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
sl=s["regions"]["jpsi"]["slices"]
c=[x for x in sl if x.get("ieta")==3 and x.get("ipt")==4]
print("34 slice keys",list(c[0].keys()) if c else None)
print(json.dumps(c[0],indent=1)[:2500] if c else "")
# 2) band stability
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/band_stability.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/reference_split.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_split.json"]:
    print("\n=====",p)
    try: d=json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception as e: print("missing",e); continue
    def walk(x,pre="",dep=0):
        if dep>2:return
        if isinstance(x,dict):
            for k,v in x.items():
                kk=pre+"/"+str(k)
                if isinstance(v,(dict,list)): print(kk,type(v).__name__,len(v)); walk(v,kk,dep+1)
                else: print(kk,"=",repr(v)[:160])
    walk(d)
