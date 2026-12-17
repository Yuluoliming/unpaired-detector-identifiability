import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/checkpoint_gauge_compare.json"))
for k,v in d["arms"].items():
    print(k, {kk:(round(vv,4) if isinstance(vv,float) else vv) for kk,vv in v["gauge"].items()}, "model", {kk:round(vv,4) for kk,vv in v["model"].items()})
print("best",d.get("best_by_summed_gauge"))
d2=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json"))
print("v17 hist keys", list(d2.keys())[:10])
rows=d2.get("rows") or d2.get("slices")
print("nrows",len(rows) if rows else None)
if rows: print(rows[0])
