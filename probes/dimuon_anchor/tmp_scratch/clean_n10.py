# -*- coding: utf-8 -*-
import json,yaml
from pathlib import Path
R=Path.cwd(); p=R/"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml"
d=yaml.safe_load(p.read_text(encoding="utf-8"))
q=set(json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n10_q.json").read_text(encoding="utf-8")))
ids={f"occ_{i:04d}" for i in range(717,909)}|{"occ_1049","occ_1050"}
before=(len(d["occurrences"]),len(d["quantities"]))
d["occurrences"]=[o for o in d["occurrences"] if o.get("occ_id") not in ids]
removed=[k for k in d["quantities"] if k in q]
for k in removed: del d["quantities"][k]
p.write_text(yaml.safe_dump(d,allow_unicode=True,sort_keys=False,width=200),encoding="utf-8")
print("before",before,"removed_occ",before[0]-len(d["occurrences"]),"removed_q",len(removed),"after",len(d["occurrences"]),len(d["quantities"]))
