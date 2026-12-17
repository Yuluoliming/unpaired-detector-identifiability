
import json
agg=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_matrix.json",encoding="utf-8"))
print(json.dumps(agg["rows"][0]["C1"], ensure_ascii=False)[:600])
print(json.dumps(agg["rows"][0]["C4"], ensure_ascii=False)[:600])
print(json.dumps(agg["rows"][0]["C2"], ensure_ascii=False)[:400])
