import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/unpaired/_probe_anchored/results.json", encoding="utf-8"))
print("keys:", list(d.keys()))
print("\nverdict:", json.dumps(d.get("verdict"), indent=1)[:2000])
