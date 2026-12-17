
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_speed.json",encoding="utf-8"))
for n,m in d["models"].items():
    print(n, sorted(m))
    for k in ("ort_cpu","torch_cpu","torch_cuda","ort_cuda","c6"):
        if k in m:
            e=m[k]
            print("  ",k, {kk:e.get(kk) for kk in ("status","mu_per_s","median_s","backend","device")}, )
    if "c6" in m: print("   c6 detail", json.dumps(m["c6"], ensure_ascii=False)[:300])
print("c6_verdict", json.dumps(d["c6_verdict"], ensure_ascii=False)[:300])
