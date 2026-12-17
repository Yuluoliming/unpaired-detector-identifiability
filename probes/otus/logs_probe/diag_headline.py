import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/diagnostic_power/results.json", encoding="utf-8"))
h = d.get("headline", {})
print("headline keys:", list(h.keys()))
print(json.dumps(h, indent=1)[:3000])
