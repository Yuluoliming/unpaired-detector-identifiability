# -*- coding: utf-8 -*-
import yaml,json
d=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
n=0
for k,v in d["quantities"].items():
    s=v.get("source") or {}
    if s.get("kind")=="text":
        print(k,json.dumps(s,ensure_ascii=False)); n+=1
    if n>=6: break
