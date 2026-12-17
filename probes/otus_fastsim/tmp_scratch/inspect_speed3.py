
import json
s=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_speed.json",encoding="utf-8"))
for k in ("task","schema","status","protocol","idle_check","load_trace_note","notes","environment"):
    print("==",k,"==")
    print(json.dumps(s.get(k), ensure_ascii=False, indent=1)[:1500])
