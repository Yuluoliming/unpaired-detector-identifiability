# -*- coding: utf-8 -*-
from pathlib import Path
import json
for p in Path("results").rglob("*.json"):
    try: t=p.read_text(encoding="utf-8")
    except: continue
    if "2.1" in t and ("peak" in t.lower() or "position" in t.lower()) and ("2.3" in t or "6.0" in t):
        print(p)
        try:
            d=json.loads(t); print(json.dumps(d,indent=1)[:2500])
        except: pass
