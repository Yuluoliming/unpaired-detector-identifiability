import json, pathlib
summ = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
s = summ["regions"]["jpsi"]["slices"][0]
print("slice keys:", list(s.keys()))
print(json.dumps(s, indent=1)[:1400])
print("\nregion-level keys:", list(summ["regions"]["jpsi"].keys()))
