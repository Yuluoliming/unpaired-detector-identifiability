import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/diagnostic_power/_reportcheck/results.json", encoding="utf-8"))
r = d["readouts"]
k = "1. metric x error matrix of effect sizes"
print(type(r[k]), list(r[k].keys())[:20] if isinstance(r[k], dict) else len(r[k]))
print(json.dumps(r[k], indent=1)[:1800])
print("\nVARIANT keys:", list(d.get("variants", {}).keys())[:20] if isinstance(d.get("variants"), dict) else type(d.get("variants")))
