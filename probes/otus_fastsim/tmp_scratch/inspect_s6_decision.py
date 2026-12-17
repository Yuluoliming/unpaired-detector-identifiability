
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_decision.json",encoding="utf-8"))
print("metrics type", type(d["metrics"]).__name__)
print(json.dumps(d["metrics"], ensure_ascii=False)[:2500])
