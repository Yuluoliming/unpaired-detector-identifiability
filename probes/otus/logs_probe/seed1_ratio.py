import json
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness/readout_Run_H_kneeAmpTrain_s1.json"
d = json.load(open(p, encoding="utf-8"))
def walk(o, prefix="", depth=0):
    if isinstance(o, dict):
        for k, v in o.items():
            if depth < 3: walk(v, prefix + "/" + str(k), depth+1)
    elif isinstance(o, list) and len(o) > 8:
        return
    else:
        low = prefix.lower()
        if any(s in low for s in ("ratio", "sigma", "peak", "purity", "retention", "median")):
            print(prefix, "=", o)
walk(d)
