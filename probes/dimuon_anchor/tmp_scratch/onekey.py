# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
print(json.dumps(d["results"][0],ensure_ascii=False)[:600])
print("counts",d["counts"])
