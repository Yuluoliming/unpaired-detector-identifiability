import json, os
from pathlib import Path
root = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint")
for run in ["Run_H_kneeAmp","Run_H_kneeAmpStd180","Run_H_kneeAmpStruct180","Run_H_kneeAmpTrain","Run_H_kneeKernel"]:
    h = root/run/"history.json"
    if not h.exists():
        print(run, "NO history"); continue
    data = json.loads(h.read_text())
    if isinstance(data, dict):
        rows = data.get("epochs") or data.get("history") or data.get("rows") or []
        keys = list(data.keys())[:8]
    else:
        rows = data; keys=None
    print(run, "n_rows", len(rows), "keys", keys)
    if rows:
        t0 = rows[0].get("timestamp") or rows[0].get("time") or rows[0].get("wall_seconds")
        t1 = rows[-1].get("timestamp") or rows[-1].get("time")
        print("   first row keys:", list(rows[0].keys())[:15])
        print("   first:", t0, " last:", t1)
        if isinstance(t0,str) and isinstance(t1,str):
            import datetime as dt
            a=dt.datetime.fromisoformat(t0); b=dt.datetime.fromisoformat(t1)
            print("   span hours:", (b-a).total_seconds()/3600, "per epoch sec:", (b-a).total_seconds()/len(rows))
