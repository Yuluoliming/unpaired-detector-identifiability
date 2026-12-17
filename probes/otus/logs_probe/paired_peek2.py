import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/paired/results.json", encoding="utf-8"))
print("mode:", d.get("mode"), "status:", d.get("status"))
print("samples:", d.get("configured_samples"))
print("wall:", d.get("total_wall_seconds"))
print("zero_pairing:", json.dumps(d.get("zero_pairing"), indent=1)[:800])
print("failures:", json.dumps(d.get("failures"), indent=1)[:600])
print("unfinished:", json.dumps(d.get("unfinished"), indent=1)[:600])
s = d.get("samples", {})
print("sample keys:", list(s.keys()))
for name in s:
    print("--", name, "keys:", list(s[name].keys())[:12])
    break
