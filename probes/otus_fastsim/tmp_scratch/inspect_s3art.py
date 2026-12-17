
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S3_baselines_v2.json",encoding="utf-8"))
print(json.dumps(d["artifacts"], ensure_ascii=False, indent=1)[:2500])
print(json.dumps(d["onnx"], ensure_ascii=False, indent=1)[:800])
print(json.dumps(d["d26"], ensure_ascii=False)[:400])
