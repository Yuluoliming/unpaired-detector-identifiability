# -*- coding: utf-8 -*-
from pathlib import Path
import json
for p in Path("results").rglob("*.json"):
    try: t=p.read_text(encoding="utf-8")
    except: continue
    if "0.965" in t:
        print(p)
        for line in t.splitlines():
            if "0.965" in line: print("   ",line.strip()[:240])
