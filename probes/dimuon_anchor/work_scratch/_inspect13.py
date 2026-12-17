
import json,glob,os
targets=[1.004716,1.043,1.011,1.005]
for p in glob.glob("results/**/*.json",recursive=True):
    try: t=open(p,errors="ignore").read()
    except: continue
    if "1.004716" in t or "1.0047" in t:
        print("HIT",p)
        d=json.load(open(p))
        print(json.dumps(d)[:600])
