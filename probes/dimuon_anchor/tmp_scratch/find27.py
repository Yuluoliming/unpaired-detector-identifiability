# -*- coding: utf-8 -*-
import json
from pathlib import Path
for p in Path("results").rglob("*.json"):
    try: d=json.loads(p.read_text(encoding="utf-8"))
    except: continue
    t=p.read_text(encoding="utf-8")
    if "27" in t and ("median" in t.lower()) and ("sparsest" in t or "reference" in t or "split" in p.name.lower() or "band" in p.name.lower()):
        if "27.0" in t or "0.27" in t or "27." in t:
            print(p)
