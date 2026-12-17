
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S4_b5_training.json",encoding="utf-8"))
print("S4 top", sorted(d))
def walk(o,pre="",lim=60):
    if isinstance(o,dict):
        for k,v in o.items():
            if isinstance(v,(int,float,str,bool)) or v is None: print(f"{pre}{k} = {v}")
            elif isinstance(v,list) and len(v)<=8: print(f"{pre}{k} = {v}")
            elif isinstance(v,dict): print(f"{pre}{k}:"); walk(v,pre+"  ")
            else: print(f"{pre}{k}: <{type(v).__name__} len={len(v)}>")
walk(d)
print("=== speed ===")
s=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_speed.json",encoding="utf-8"))
print("protocol", json.dumps(s["protocol"], ensure_ascii=False)[:700])
print("idle_check", json.dumps(s["idle_check"], ensure_ascii=False)[:900])
print("load_trace_note", s.get("load_trace_note"))
print("environment", json.dumps(s["environment"], ensure_ascii=False)[:500])
