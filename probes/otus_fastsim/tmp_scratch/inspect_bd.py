
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S3_baselines_v2.json",encoding="utf-8"))
bd=d["diff_vs_v1"]["b0e_quantiles"]["boundary_diagnostics"]
print(json.dumps(bd, ensure_ascii=False, indent=1)[:2000])
