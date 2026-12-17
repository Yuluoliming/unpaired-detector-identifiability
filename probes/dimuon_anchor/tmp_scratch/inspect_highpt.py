# -*- coding: utf-8 -*-
import json
from pathlib import Path
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_highpt_seed40/summary.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_highpt_gate.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_highpt/summary.json"]:
    print("\n=====",p)
    try: d=json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception as e: print("missing",e);continue
    print(json.dumps(d,indent=1)[:4000])
