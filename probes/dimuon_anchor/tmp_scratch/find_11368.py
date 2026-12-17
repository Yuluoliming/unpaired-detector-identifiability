# -*- coding: utf-8 -*-
import json
from pathlib import Path
for p in Path("results").rglob("*.json"):
    try: t=p.read_text(encoding="utf-8")
    except: continue
    if "11368" in t or "11,368" in t or "2358" in t:
        print(p)
        for line in t.splitlines():
            if "11368" in line or "11,368" in line or "2358" in line: print("  ",line.strip()[:300])
