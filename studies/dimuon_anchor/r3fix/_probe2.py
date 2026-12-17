
import json,re
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
# injection json
d=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_apT_eta.json").read_text(encoding="utf-8"))
print("INJ top:", list(d.keys()))
def walk(o,pre="",depth=0):
    if depth>2: return
    if isinstance(o,dict):
        for k,v in o.items():
            if isinstance(v,dict): print(" "*depth,pre+k,"->",list(v.keys())[:12]); walk(v,pre+k+".",depth+1)
            elif isinstance(v,list): print(" "*depth,pre+k,"-> list",len(v), (list(v[0].keys())[:8] if v and isinstance(v[0],dict) else v[:3]))
            else: print(" "*depth,pre+k,"=",v)
walk(d)
print("---- fisher_normalized.json")
f=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_normalized.json").read_text(encoding="utf-8"))
print(json.dumps(f,indent=1)[:2500])
