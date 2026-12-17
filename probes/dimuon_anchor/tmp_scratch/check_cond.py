
import json
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_reconcile.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json"]:
    d=json.loads((R/f).read_text(encoding="utf-8"))
    print("=== ",f)
    def walk(o,pre=""):
        if isinstance(o,dict):
            for k,v in o.items():
                if isinstance(v,(dict,list)): walk(v,pre+"/"+k)
                elif "cond" in k or "penalty" in k or "median" in k or "marginal" in k:
                    print(pre+"/"+k,"=",v)
        elif isinstance(o,list):
            pass
    walk(d)
