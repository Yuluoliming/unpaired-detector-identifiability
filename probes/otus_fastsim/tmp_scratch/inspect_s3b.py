
import json
obj = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S3_baselines_v2.json", encoding="utf-8"))
for k in ["caliber","row_counts","grid","parameter_counts","b0phi_summary","b0e","onnx","onnx_consistency","artifacts","d26"]:
    print("==", k)
    print(json.dumps(obj.get(k), ensure_ascii=False, indent=1)[:1800])
