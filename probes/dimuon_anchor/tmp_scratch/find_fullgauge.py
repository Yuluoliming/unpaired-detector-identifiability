# -*- coding: utf-8 -*-
from pathlib import Path
for p in Path("results").rglob("*.json"):
    try: t=p.read_text(encoding="utf-8")
    except: continue
    if "45.6" in t or "3.57" in t or "34.5" in t:
        print(p)
        for line in t.splitlines():
            if "45.6" in line or "3.57" in line or "34.5" in line: print("   ",line.strip()[:240])
