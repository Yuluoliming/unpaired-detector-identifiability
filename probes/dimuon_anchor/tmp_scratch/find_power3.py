# -*- coding: utf-8 -*-
from pathlib import Path
for p in Path("code").rglob("*.py"):
    t=p.read_text(encoding="utf-8",errors="ignore")
    if "power" in t.lower() or "0.33" in t:
        print("====",p)
        for i,line in enumerate(t.splitlines(),1):
            if "power" in line.lower() or "0.33" in line or "twelve" in line.lower(): print(i,line.strip()[:200])
