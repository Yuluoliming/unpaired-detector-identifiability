import json
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code\t6_b0_bench_smoke.json", encoding="utf-8"))
print("benchmark:", d["benchmark"])
print("inputs:", json.dumps(d["inputs"], indent=1))
print("model:", d["model"]["model_id"], d["model"]["params_version"], d["model"]["opset"], d["model"]["size_bytes"])
print("params:", d.get("params"))
print("notes tail:", d["notes"][-1])
print("n results:", len(d["results"]), [ (r["backend"], r["device"], r["thread_mode"]) for r in d["results"]])
