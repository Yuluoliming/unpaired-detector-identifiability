
import json
obj = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/decision_smoke_out.json", encoding="utf-8"))
n1 = obj["candidates"]["N1"]["layer1"]
print("keys:", list(n1))
print("checks type:", type(n1["checks"]).__name__)
print(json.dumps(n1["checks"], ensure_ascii=False, indent=1)[:1800])
print("C5:", json.dumps(n1.get("C5"), ensure_ascii=False)[:600])
print("conditions:", json.dumps(n1.get("conditions"), ensure_ascii=False)[:400])
print("fallback:", json.dumps(n1.get("fallback"), ensure_ascii=False)[:400])
print("second:", json.dumps(obj["second_layer"], ensure_ascii=False)[:300])
