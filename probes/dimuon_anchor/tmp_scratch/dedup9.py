# -*- coding: utf-8 -*-
import json
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n9_q.json",encoding="utf-8"))
q.pop("injection_width_rise",None)
json.dump(q,open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n9_q.json","w",encoding="utf-8"),indent=1,ensure_ascii=False)
print(len(q))
