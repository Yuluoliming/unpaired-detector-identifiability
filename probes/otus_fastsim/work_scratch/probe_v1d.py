import json
d = json.load(open("D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/manifest.json", encoding="utf-8"))
g = d["golden_values"]
print(json.dumps(g, ensure_ascii=False)[:2500])
