# -*- coding: utf-8 -*-
from pathlib import Path
for base in ["results","docs","code","deliverables","work"]:
    for p in Path(base).rglob("*"):
        if not p.is_file(): continue
        if p.suffix.lower() not in {".json",".md",".py",".txt",".csv"}: continue
        try: t=p.read_text(encoding="utf-8",errors="ignore")
        except: continue
        for pat in ["11,368","11368","2358 counts","2,358"]:
            if pat in t:
                print(p,pat)
