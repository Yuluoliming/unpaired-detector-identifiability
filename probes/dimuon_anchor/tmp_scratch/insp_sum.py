import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json"))
print(d.keys())
print(d["regions"].keys())
print(d["regions"]["jpsi"].keys())
print(json.dumps(d["regions"]["jpsi"]["inclusive"],indent=1)[:800])
