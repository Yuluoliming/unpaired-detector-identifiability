# -*- coding: utf-8 -*-
import yaml
d=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
for k in sorted(d["quantities"]):
    s=d["quantities"][k]
    print(k,"|",s.get("category"),"|",s.get("description","")[:90])
