# -*- coding: utf-8 -*-
import json
from pathlib import Path
d = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify")/"T8a-r"/"V2_alpha_n.json").read_text(encoding="utf-8"))
e = d["data_tables"]["psi2s"]["cells"]["e3_p1"]
print(json.dumps(e, indent=1)[:3000])
print("---- stability e3_p1", json.dumps(d["data_tables"]["psi2s"]["stability"]["e3_p1"], indent=1))
