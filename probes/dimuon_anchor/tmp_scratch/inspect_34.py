# -*- coding: utf-8 -*-
import json
from pathlib import Path
s=json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
sl=s["regions"]["jpsi"]["slices"]
print(json.dumps(sl[-1],indent=1)[:4000])
