import json
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness/seed_readout_runs.json"
d = json.load(open(p, encoding="utf-8"))
print("keys:", list(d.keys()))
print(json.dumps(d, indent=1)[:1500])
