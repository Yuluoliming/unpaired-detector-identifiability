
import json
agg=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_matrix.json",encoding="utf-8"))
print(json.dumps(agg, ensure_ascii=False)[:800])
print("---- rows keys:", list(agg.get("rows",[{}])[0].keys()))
