# -*- coding: utf-8 -*-
from pathlib import Path
for p in Path("tmp").rglob("*"):
    if not p.is_file(): continue
    if p.suffix.lower() not in {".py",".json",".md",".txt",".out"}: continue
    try: t=p.read_text(encoding="utf-8",errors="ignore")
    except: continue
    if ("0.33" in t or "twelve" in t.lower()) and "power" in t.lower():
        print(p)
