# -*- coding: utf-8 -*-
from pathlib import Path
for base in ["results","docs"]:
    for p in Path(base).rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".json",".md"}: continue
        if "lit" in p.parts: continue
        t=p.read_text(encoding="utf-8",errors="ignore")
        if ("2.09" in t and "2.33" in t) or ("2.1" in t and "2.3" in t and "6.0" in t) or "off_MeV" in t:
            print(p)
