import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/staged_calibration/results.json", encoding="utf-8"))
blk = d["staged"]["staged_freeze"]["all"]
print("keys:", list(blk.keys()))
for k in blk:
    v = blk[k]
    if isinstance(v, (int,float,str)):
        print(k, "=", v)
    elif isinstance(v, dict):
        print(k, "dict keys:", list(v.keys())[:8])
