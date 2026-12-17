
import json,glob
for f in glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*.json"):
    try: d=json.load(open(f))
    except Exception: continue
    s=json.dumps(d)
    if "1.76" in s or "0.0176" in s or "-1.59" in s:
        print("HIT", f)
