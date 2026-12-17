# -*- coding: utf-8 -*-
import json
from pathlib import Path
for p in Path("results").rglob("*.json"):
    try: t=p.read_text(encoding="utf-8")
    except: continue
    low=t.lower()
    if "power" in low and ("0.33" in t or "0.330" in t):
        print(p)
        d=json.loads(t)
        print(json.dumps(d,indent=1)[:3000])
