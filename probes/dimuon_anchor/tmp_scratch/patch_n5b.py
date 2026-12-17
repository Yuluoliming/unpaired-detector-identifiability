# -*- coding: utf-8 -*-
import json, yaml
from pathlib import Path
ROOT=Path.cwd(); yam=ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml"
spec=yaml.safe_load(yam.read_text(encoding="utf-8"))
q=json.loads((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n5_q1.json").read_text(encoding="utf-8"))
for k in ("z_slices_list","z_slices","z_removed"):
    spec["quantities"][k]=q[k]
yam.write_text(yaml.safe_dump(spec,allow_unicode=True,sort_keys=False,width=200),encoding="utf-8")
print("ok")
