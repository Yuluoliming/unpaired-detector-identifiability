
import json
o=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_eval/B0__12354.json",encoding="utf-8"))
print(json.dumps(o["dataset"], ensure_ascii=False, indent=1)[:1200])
print("C6:", o.get("C6"))
print("halves:", o["halves"])
print("event_identity:", json.dumps(o["evaluations"]["Bprime"].get("event_identity"), ensure_ascii=False)[:400])
