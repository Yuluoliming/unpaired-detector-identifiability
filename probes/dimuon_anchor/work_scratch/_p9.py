
import json,glob,os
print(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_sweep.json").read())
for d in ["v29_ftail002","v29_ftail004","v29_ftail008","v26_meanlim"]:
    p=f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{d}/hist_validation.json"
    j=json.load(open(p))
    rows=j.get("rows",j)
    def ok(r):
        try:
            ratio=r["ratio"]
            return abs(ratio-1)<=0.10
        except Exception: return None
    if isinstance(rows,list):
        n=sum(1 for r in rows if ok(r))
        print(d, "n",len(rows),"pass",n)
    else:
        print(d, list(j)[:10])
