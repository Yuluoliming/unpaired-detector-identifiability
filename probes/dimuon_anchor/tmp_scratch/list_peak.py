# -*- coding: utf-8 -*-
from pathlib import Path
for p in Path("results").rglob("*.json"):
    n=p.name.lower()
    if "peak" in n or "position" in n or "shape" in n or "fwhm" in n:
        print(p)
