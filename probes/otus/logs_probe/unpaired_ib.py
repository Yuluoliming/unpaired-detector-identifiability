import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/unpaired/_probe_anchored/results.json", encoding="utf-8"))
ib = d.get("information_budget")
print("information_budget:", json.dumps(ib, indent=1)[:2500] if ib else None)
sens = d.get("sensitivity")
print("\nsensitivity keys:", list(sens.keys()) if isinstance(sens, dict) else type(sens))
print(json.dumps(sens, indent=1)[:1500] if sens else None)
