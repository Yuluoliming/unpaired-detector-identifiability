import json
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/diagnostic_power/_selfcheck/results.json"
d = json.load(open(p, encoding="utf-8"))
print("blind_spots:", json.dumps(d["blind_spots"], indent=1)[:1500])
print("\ncounts:", json.dumps(d["counts"], indent=1)[:500])
print("\nvalidation:", json.dumps(d["validation"], indent=1)[:500])
print("\nreadouts keys:", list(d["readouts"].keys())[:10] if isinstance(d["readouts"], dict) else type(d["readouts"]))
