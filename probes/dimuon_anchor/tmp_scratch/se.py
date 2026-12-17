
import json, os
p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json"
print("exists", os.path.exists(p))
if os.path.exists(p):
    d = json.load(open(p))
    def walk(o, pre=""):
        if isinstance(o, dict):
            for k,v in o.items():
                if isinstance(v,(int,float,str)) and len(str(v))<120: print(f"{pre}{k} = {v}")
                elif isinstance(v,dict): walk(v, pre+k+".")
    walk(d)
