
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S1_caliber_effect.json",encoding="utf-8"))
print("top", sorted(d))
def walk(o,pre=""):
    if isinstance(o,dict):
        for k,v in o.items():
            if isinstance(v,(int,float,str,bool)) or v is None: print(f"{pre}{k} = {v}")
            elif isinstance(v,list) and len(v)<=5: print(f"{pre}{k} = {v}")
            elif isinstance(v,dict): print(f"{pre}{k}:"); walk(v,pre+"  ")
            else: print(f"{pre}{k}: <{type(v).__name__} len={len(v)}>")
walk(d)
