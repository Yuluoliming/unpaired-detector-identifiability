# -*- coding: utf-8 -*-
import json,yaml
from pathlib import Path
R=Path.cwd(); p=R/"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml"
d=yaml.safe_load(p.read_text(encoding="utf-8"))
q=set(json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n10_q.json").read_text(encoding="utf-8")))
before=(len(d["occurrences"]),len(d["quantities"]))
d["occurrences"]=[o for o in d["occurrences"] if o["quantity"] not in q]
for k in list(d["quantities"]):
    if k in q: del d["quantities"][k]
p.write_text(yaml.safe_dump(d,allow_unicode=True,sort_keys=False,width=200),encoding="utf-8")
print("before",before,"after",len(d["occurrences"]),len(d["quantities"]))
