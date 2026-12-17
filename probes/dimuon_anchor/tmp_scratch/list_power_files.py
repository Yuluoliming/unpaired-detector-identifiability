# -*- coding: utf-8 -*-
from pathlib import Path
for p in Path("results").rglob("*"):
    if p.is_file() and ("power" in p.name.lower() or "q8" in p.name.lower() or "closure" in p.name.lower()):
        print(p)
