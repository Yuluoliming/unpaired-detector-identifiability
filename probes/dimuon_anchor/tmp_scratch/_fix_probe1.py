import json
a=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"))
rows=[]
for reg,v in a["regions"].items():
    for r in v.get("rows",[]):
        rows.append((reg,r["ratio"]))
print("n",len(rows))
import math
print("abs<=0.1",sum(1 for _,x in rows if abs(x-1)<=0.1))
print("log<=log1.1",sum(1 for _,x in rows if abs(math.log(x))<=math.log(1.1)))
print("abs<=0.105",sum(1 for _,x in rows if abs(x-1)<=0.105))
print("by region", {reg:sum(1 for r,x in rows if r==reg and abs(x-1)<=0.1) for reg in set(r for r,_ in rows)})
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_closure.json"))
print("corrected_closure keys", list(d.keys())[:12])
print(json.dumps(d,indent=1)[:800])
