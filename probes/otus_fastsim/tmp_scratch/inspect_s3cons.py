
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S3_onnx_consistency.json",encoding="utf-8"))
print("top", sorted(d))
print("protocol", json.dumps(d.get("protocol"), ensure_ascii=False)[:500])
for name,m in (d.get("models") or {}).items():
    fl={k:{kk:v.get(kk) for kk in ("max_abs_diff","mean_abs_diff","n_gt_1e_3","frac_gt_1e_3")} for k,v in m["floats"].items()}
    print(name, m.get("onnx_size_bytes"), m.get("onnx_sha256","")[:12], json.dumps(fl), "ints", m.get("int_exact_mismatches"))
