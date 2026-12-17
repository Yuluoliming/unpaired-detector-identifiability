# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json",encoding="utf-8"))
print(type(d), list(d.keys())[:10] if isinstance(d,dict) else len(d))
print(json.dumps(d,ensure_ascii=False)[:1500])
