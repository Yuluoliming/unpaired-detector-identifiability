import json, os
p = "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/golden_values.json"
print(os.path.getsize(p))
d = json.load(open(p, encoding="utf-8"))
print("keys", list(d.keys()))
for k in d:
    if "categ" in k or "cat" in k:
        print("==", k, json.dumps(d[k], ensure_ascii=False)[:800])
