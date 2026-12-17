
import json, glob, os
hits=[]
for p in glob.glob("results/**/*.json", recursive=True):
    try: d=json.load(open(p))
    except Exception: continue
    s=json.dumps(d)
    if '"soft"' in s and ("pass" in s or "mean_log_sq" in s):
        hits.append(p)
print(len(hits))
for p in hits[:20]: print(p)
