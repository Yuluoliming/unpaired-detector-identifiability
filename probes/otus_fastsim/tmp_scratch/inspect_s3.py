
import json
p="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S3_baselines_v2.json"
d=json.load(open(p,encoding="utf-8"))
print("S3 top", sorted(d))
def walk(o,pre=""):
    if isinstance(o,dict):
        for k,v in o.items():
            if isinstance(v,(int,float,str,bool)) or v is None: print(f"{pre}{k} = {v}")
            elif isinstance(v,list) and len(v)<=6: print(f"{pre}{k} = {v}")
            elif isinstance(v,dict): 
                print(f"{pre}{k}:")
                walk(v,pre+"  ")
            else: print(f"{pre}{k}: <{type(v).__name__} len={len(v)}>")
walk(d)
