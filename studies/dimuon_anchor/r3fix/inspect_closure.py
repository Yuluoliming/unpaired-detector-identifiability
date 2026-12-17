
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_seed40_100/hist_validation.json"))
print(list(d.keys()))
r=d["regions"]["jpsi"]
print(list(r.keys())[:12])
print("estimator:", r.get("estimator"), "n:", r.get("n_cells"))
rows=r["rows"]
print("nrows", len(rows))
print(json.dumps(rows[0],indent=1)[:600])
sel=[x for x in rows if x.get("ipt") in (1,2,3)]
print("n sel", len(sel))
print("ratio range", min(x["ratio"] for x in sel), max(x["ratio"] for x in sel))
print("cell 0,3:", json.dumps([x for x in rows if x.get("ieta")==0 and x.get("ipt")==3][:1]))
