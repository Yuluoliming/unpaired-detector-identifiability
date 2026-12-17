import json, os
p = "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/manifest.json"
print("exists", os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else "")
d = json.load(open(p, encoding="utf-8"))
print("top keys", list(d.keys()))
g = d.get("golden_values") or d.get("self_checks") or {}
print("golden keys", list(g.keys())[:20])
print(json.dumps(d, ensure_ascii=False)[:300])
