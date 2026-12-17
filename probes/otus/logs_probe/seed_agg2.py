import json
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness/seed_readout_runs.json"
d = json.load(open(p, encoding="utf-8"))
runs = d["runs"]
print(type(runs), len(runs))
if isinstance(runs, dict):
    for k, v in runs.items():
        print("key:", k, "subkeys:", list(v.keys())[:8] if isinstance(v, dict) else type(v))
        if isinstance(v, dict):
            print(json.dumps({kk: v[kk] for kk in list(v.keys())[:4]}, indent=1)[:500])
else:
    print(json.dumps(runs[0], indent=1)[:800])
