
import json,sys
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
def keys(p):
    d=json.loads((R/p).read_text(encoding="utf-8"))
    return d
a=keys("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json")
print("ANALYTIC top keys:", list(a.keys()))
for k,v in a.items():
    if isinstance(v,dict):
        print(" ",k,"->",list(v.keys())[:15])
    elif isinstance(v,list):
        print(" ",k,"-> list len",len(v), "first:", (list(v[0].keys()) if v and isinstance(v[0],dict) else v[:3]))
    else:
        print(" ",k,"->",v if not isinstance(v,str) or len(v)<100 else v[:100])
print("cells0:", list(a["cells"][0].keys()) if "cells" in a else None)
c=a["cells"][0]
for k,v in c.items():
    if isinstance(v,list):
        print("   cell0",k,"len",len(v), v[:4])
    elif isinstance(v,dict):
        print("   cell0",k,"dict keys",list(v.keys())[:10])
    else:
        print("   cell0",k,"=",v)
