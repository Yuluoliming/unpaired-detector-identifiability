# -*- coding: utf-8 -*-
import yaml
d=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
for k,v in d["quantities"].items():
    if "core" in k or "gauge" in k or "26" in str(v):
        print(k, "|", v.get("category"), "|", (v.get("description") or "")[:80])
