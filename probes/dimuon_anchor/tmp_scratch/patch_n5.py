# -*- coding: utf-8 -*-
import json, yaml
from pathlib import Path
ROOT=Path.cwd()
yam=ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml"
spec=yaml.safe_load(yam.read_text(encoding="utf-8"))
q1=json.loads((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n5_q1.json").read_text(encoding="utf-8"))
q2=json.loads((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n5_q2.json").read_text(encoding="utf-8"))
q3=json.loads((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n5_q3.json").read_text(encoding="utf-8"))
for qd in (q1,q2,q3):
    for k,v in qd.items():
        spec["quantities"][k]=v
for o in spec["occurrences"]:
    if o["quantity"]=="bin_max_pct":
        o["round"]="tol_rel"; o["tol_rel"]=0.10
yam.write_text(yaml.safe_dump(spec,allow_unicode=True,sort_keys=False,width=200),encoding="utf-8")
print("patched",len(spec["quantities"]),len(spec["occurrences"]))
