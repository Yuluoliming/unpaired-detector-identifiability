import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/diagnostic_power/results.json", encoding="utf-8"))
print("top keys:", list(d.keys()))
s = d.get("samples")
if isinstance(s, dict):
    k = list(s.keys())[0]
    print("sample", k, "keys:", list(s[k].keys())[:12])
    print(json.dumps(s[k], indent=1)[:1200])
print("\nsearch detection counts:")
for k, v in d.items():
    if isinstance(v, dict) and any("detection" in str(kk).lower() or "count" in str(kk).lower() for kk in v.keys()):
        print(k, list(v.keys())[:10])
