
import json
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
d=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance_19cell.json").read_text())
print(list(d.keys()))
for k,v in d.items():
    if isinstance(v,(str,int,float)): print(k,"=",v)
    elif isinstance(v,list): print(k,"list",len(v),v[:3])
    elif isinstance(v,dict): print(k,"dict keys",list(v.keys()))
print("eigen",d.get("eigen"))
print("pass",d.get("pass"))
print("fisher",json.dumps(d.get("fisher"),indent=1)[:2500])
print("corr_summary",d.get("corr_summary"))
