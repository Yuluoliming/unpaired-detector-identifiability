# -*- coding: utf-8 -*-
from pathlib import Path
import json
for p in Path("results").rglob("*.json"):
    try: t=p.read_text(encoding="utf-8")
    except: continue
    if "-7.8" in t or "12.4" in t or "0.940" in t or "1.063" in t:
        print(p)
        for line in t.splitlines():
            if "-7.8" in line or "12.4" in line or "0.940" in line or "1.063" in line: print("   ",line.strip()[:220])
