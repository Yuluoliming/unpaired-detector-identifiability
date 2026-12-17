# -*- coding: utf-8 -*-
from pathlib import Path
import json
for base in ["results","docs","code","deliverables"]:
    for p in Path(base).rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".json",".md",".py",".txt"}: continue
        try: t=p.read_text(encoding="utf-8",errors="ignore")
        except: continue
        if "80" in t and ("power" in t.lower()) and ("0.33" in t or "twelve" in t.lower()):
            print(p)
            for line in t.splitlines():
                if "0.33" in line or "twelve" in line.lower() or "power" in line.lower(): print("   ",line.strip()[:300])
