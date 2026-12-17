# -*- coding: utf-8 -*-
import yaml
from pathlib import Path
p=Path.cwd()/"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml"
d=yaml.safe_load(p.read_text(encoding="utf-8"))
print("before",len(d["occurrences"]),len(d["quantities"]))
d["occurrences"]=d["occurrences"][:727]
p.write_text(yaml.safe_dump(d,allow_unicode=True,sort_keys=False,width=200),encoding="utf-8")
print("after",len(d["occurrences"]),len(d["quantities"]))
