
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_decision.json",encoding="utf-8"))
for n,r in d["metrics"].items():
    print(n, "C6", {k:r["C6"].get(k) for k in ("cpu_mu_per_s","gpu_mu_per_s","source")},
          "C5 recs", sorted(r.get("C5") or {}))
print("best layer1", json.dumps(d["best_baselines"]["layer1"], ensure_ascii=False))
print("best detail", json.dumps(d["best_baselines"], ensure_ascii=False)[:600])
print("selection", json.dumps(d.get("selection"), ensure_ascii=False)[:400])
print("problems", d["problems"])
print("notes", json.dumps(d["notes"], ensure_ascii=False)[:700])
print("speed_inputs", json.dumps(d["speed_inputs"], ensure_ascii=False)[:300])
print("git", json.dumps(d["git"]))
