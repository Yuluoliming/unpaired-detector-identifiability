import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/structscale/results.json", encoding="utf-8"))
print("arms keys:", list(d["arms"].keys()) if isinstance(d.get("arms"), dict) else type(d.get("arms")))
a = d["arms"]
for arm in a:
    print("--", arm, list(a[arm].keys())[:8])
print("\narms_summary:", json.dumps(d.get("arms_summary"), indent=1)[:1200])
