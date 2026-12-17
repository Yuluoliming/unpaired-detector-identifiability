import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json", encoding="utf-8"))
print("keys:", list(d.keys()))
print(json.dumps(d, ensure_ascii=False, indent=1)[:3000])
