# -*- coding: utf-8 -*-
import yaml
d=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
for k in sorted(d["quantities"]):
    if "sample" in k or "1500" in k or "min" in k and "event" in k:
        print(k,d["quantities"][k].get("description","")[:100])
