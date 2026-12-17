# -*- coding: utf-8 -*-
from pathlib import Path
for base in ["results","docs","code"]:
    for p in Path(base).rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".json",".py",".md"}: continue
        if "lit" in p.parts: continue
        try: t=p.read_text(encoding="utf-8",errors="ignore")
        except: continue
        if ("1e-4" in t or "1e-04" in t) and ("angular" in t.lower() or "phi" in t.lower()):
            if "resolution" in t.lower() or "angular" in t.lower():
                print(p)
