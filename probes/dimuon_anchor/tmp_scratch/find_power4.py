# -*- coding: utf-8 -*-
from pathlib import Path
for p in Path("docs").rglob("*.md"):
    if "lit" in p.parts: continue
    t=p.read_text(encoding="utf-8",errors="ignore")
    if ("0.33" in t or "0.330" in t) and ("power" in t.lower() or "twelve" in t.lower()):
        print("====",p)
        for i,line in enumerate(t.splitlines(),1):
            if "0.33" in line or "power" in line.lower() or "twelve" in line.lower(): print(i,line.strip()[:260])
