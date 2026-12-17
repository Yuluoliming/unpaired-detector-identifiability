# -*- coding: utf-8 -*-
import yaml
d=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
for k in sorted(d["quantities"]):
    s=d["quantities"][k]
    txt=(s.get("description","") or "")
    if any(w in k.lower() for w in ["core","gauge","fwhm","peak","full","split","power","nuis","arm","seed","median","fwhm"]):
        print(k,"|",s.get("category"),"|",txt[:85])
