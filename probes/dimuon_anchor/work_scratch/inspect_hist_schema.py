import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"))
print(list(d.keys()))
for r,b in d["regions"].items():
    if r=="z": continue
    print(r, type(b), list(b.keys()) if isinstance(b,dict) else "")
    rows=b.get("rows") if isinstance(b,dict) else None
    print(type(rows), len(rows) if hasattr(rows,"__len__") else "")
    if rows:
        print(rows[0] if isinstance(rows,list) else list(rows.items())[:1])
    break
